import torch
import torch.nn as nn
import torch.nn.functional as F
from operations import *  # 使用*引入，可以直接使用该文件中所有的函数
from torch.autograd import Variable
from genotypes import PRIMITIVES
from genotypes import Genotype
import random
from entmax15 import entmax15
# 混合操作
class MixedOp(nn.Module):

    def __init__(self, C, stride):
        super(MixedOp, self).__init__()
        # 定义操作空间，ModuleList是存放网络结构的List
        self._ops = nn.ModuleList()
        for primitive in PRIMITIVES:
            op = OPS[primitive](C, stride, False)   # 从字典OPS中取得对应操作并进行计算
            if 'pool' in primitive:     # 判定当前索引是否为pool，取到pool操作则在后面紧跟BatchNorm层
                op = nn.Sequential(op, nn.BatchNorm2d(C, affine=False))
            self._ops.append(op)

    # 每个操作乘上对应的参数w，求和形成混合操作的前向传播
    def forward(self, x, weights):
        return sum(w * op(x) for w, op in zip(weights, self._ops))

    def forward_sub(self, x, weights):
        return sum(w * op(x).detach() for w, op in zip(weights, self._ops))


# 构建Cell
class Cell(nn.Module):

    # C_prev_prev是上上一个输入的通道，C_prev是上一个输入的通道
    def __init__(self, steps, multiplier, C_prev_prev, C_prev, C, reduction, reduction_prev):
        super(Cell, self).__init__()
        self.reduction = reduction
        # 判断是否是上一个reduction cell
        # 由于上一个Cell为reduction cell时，上上一个Cell的跳跃输出与当前Cell的输入尺寸(h,w)不匹配，所以需要进行一个Reduce操作
        if reduction_prev:
            # preprocess0为当前Cell的input0, preprocess1为当前Cell的input1
            self.preprocess0 = FactorizedReduce(C_prev_prev, C, affine=False)
        else:
            self.preprocess0 = ReLUConvBN(C_prev_prev, C, 1, 1, 0, affine=False)
        self.preprocess1 = ReLUConvBN(C_prev, C, 1, 1, 0, affine=False)
        self._steps = steps    # 每个Cell中待搜索的节点
        self._multiplier = multiplier    # 当前已搜索节点

        self._ops = nn.ModuleList()
        self._bns = nn.ModuleList()
        for i in range(self._steps):
            # 2代表Cell中两个原始输入节点
            for j in range(2 + i):
                # reduction是对原始输入的两个节点进行尺寸缩减
                stride = 2 if reduction and j < 2 else 1
                op = MixedOp(C, stride)
                # _ops中存储的是每个节点的混合操作
                self._ops.append(op)

    def forward(self, s0, s1, weights):
        s0 = self.preprocess0(s0)
        s1 = self.preprocess1(s1)

        states = [s0, s1]
        offset = 0
        # h为输入，weights为权重参数,j为操作长度
        for i in range(self._steps):
            s = sum(self._ops[offset + j](h, weights[offset + j]) for j, h in enumerate(states))
            offset += len(states)     # offset记录上一个节点的最后一个输入的位置，即下一个节点的起始位置。由于weight，和_ops是顺序存放所有的操做的输入和权重。
            states.append(s)     # 当前节点的输出加入下一个节点的输入列表

        return torch.cat(states[-self._multiplier:], dim=1)

    def forward_subnet(self, s0, s1, weights):
        """
        用于子网推理，所有 op(x) 的计算图都 detach，不影响 alpha 的梯度。
        """
        s0 = self.preprocess0(s0)
        s1 = self.preprocess1(s1)
        states = [s0, s1]
        offset = 0

        for i in range(self._steps):
            s = sum(self._ops[offset + j].forward_sub(h, weights[offset + j]) for j, h in enumerate(states))
            offset += len(states)
            states.append(s)

        return torch.cat(states[-self._multiplier:], dim=1)


# 构建supernet
class Network(nn.Module):

    def __init__(self, C, num_classes, layers, criterion, steps=4, multiplier=4, stem_multiplier=3):
        super(Network, self).__init__()
        self._C = C
        self._num_classes = num_classes
        self._layers = layers
        self._criterion = criterion    # 损失计算
        self._steps = steps
        self._multiplier = multiplier
        self.temperature = 1.0

        C_curr = stem_multiplier * C      # 扩大通道数
        # 对头部进行处理
        self.stem = nn.Sequential(
            nn.Conv2d(3, C_curr, 3, padding=1, bias=False),     # 原始输入为rgb三通道图像
            nn.BatchNorm2d(C_curr)
        )

        C_prev_prev, C_prev, C_curr = C_curr, C_curr, C
        self.cells = nn.ModuleList()
        reduction_prev = False
        for i in range(layers):
            if i in [layers // 3, 2 * layers // 3]:   # 在三分之一处和三分之二处使用reduction cell
                C_curr *= 2        # 通道数扩大，扩大特征图的数量，以提取更多特征
                reduction = True
            else:
                reduction = False
            # 虽然Cell的输入尺寸和通道可能不同，但是结构相同
            cell = Cell(steps, multiplier, C_prev_prev, C_prev, C_curr, reduction, reduction_prev)
            reduction_prev = reduction
            self.cells += [cell]
            # 由于Cell中每个节点都可能作为输出，所以supernet中，当前输入的维度会扩大
            C_prev_prev, C_prev = C_prev, multiplier * C_curr

        self.global_pooling = nn.AdaptiveAvgPool2d(1)   # 构建平均pooling，size为1*1
        self.classifier = nn.Linear(C_prev, num_classes)     # 线性层，用于分类

        self._initialize_alphas()     # 初始化参数

    # 新建一个Network,并将其及其参数复制到指定的目录
    def new(self):
        model_new = Network(self._C, self._num_classes, self._layers, self._criterion).cuda()
        for x, y in zip(model_new.arch_parameters(), self.arch_parameters()):
            x.data.copy_(y.data)
        return model_new

    def set_temperature(self, current_epoch, total_epochs):
        temp_start = 5.0
        temp_mid = 1.0
        temp_final = 0.05
        warmup_epochs = 10

        if current_epoch < warmup_epochs:
            # 前 20 轮线性下降到 1.0
            self.temperature = temp_start - (temp_start - temp_mid) * current_epoch / warmup_epochs
        else:
            # 剩下的 epoch 从 1.0 继续下降到 0.1
            remaining_epochs = total_epochs - warmup_epochs
            decay_epoch = current_epoch - warmup_epochs
            self.temperature = temp_mid - (temp_mid - temp_final) * decay_epoch / max(1, remaining_epochs)

        # 防止温度小于 final 值
        self.temperature = max(self.temperature, temp_final)


    # 前向传播
    def forward(self, input):

        s0 = s1 = self.stem(input)      # 处理头部
        for i, cell in enumerate(self.cells):
            if cell.reduction:
                weights = entmax15(self.alphas_reduce, dim=-1, T=self.temperature)     # 用softmax对cell进行赋值
            else:
                weights = entmax15(self.alphas_normal, dim=-1, T=self.temperature)
            # 迭代传播Cell
            s0, s1 = s1, cell(s0, s1, weights)
        out = self.global_pooling(s1)      # s1中存储Cell的最终输出
        logits = self.classifier(out.view(out.size(0), -1))        # 经过线性分类层的最终结果
        return logits

    def forward_subnet(self, input, mask_normal=None, mask_reduce=None):
        s0 = s1 = self.stem(input)

        for i, cell in enumerate(self.cells):
            if cell.reduction:
                weights = entmax15(self.alphas_reduce, dim=-1, T=self.temperature)
                if mask_reduce is not None:
                    weights = weights * mask_reduce + 1e-8
                    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)
            else:
                weights = entmax15(self.alphas_normal, dim=-1, T=self.temperature)
                if mask_normal is not None:
                    weights = weights * mask_normal + 1e-8
                    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

            # ✅ 显式调用 forward_subnet
            s0, s1 = s1, cell.forward_subnet(s0, s1, weights)

        out = self.global_pooling(s1)
        logits = self.classifier(out.view(out.size(0), -1))
        return logits
    # 计算loss
    def _loss(self, input, target, loss_causal, lamda):
        logits = self(input)
        loss_1 = self._criterion(logits, target)
        loss_2 = loss_causal
        return loss_1 + lamda * loss_2

    # 初始化参数
    def _initialize_alphas(self):
        # 计算边数总数，_steps为中间节点的数量
        k = sum(1 for i in range(self._steps) for n in range(2 + i))
        num_ops = len(PRIMITIVES)    # 操作的数量

        # α_normal和α_reduce存储的是架构参数tensor，行为边数，列为操作数，行列表示某条边选择某个操作
        # self.alphas_normal = Variable(1e-3 * torch.randn(k, num_ops).cuda(), requires_grad=True)
        # self.alphas_reduce = Variable(1e-3 * torch.randn(k, num_ops).cuda(), requires_grad=True)
        self.alphas_normal = Variable(10*torch.ones(k, num_ops).cuda()+1e-3 * torch.randn(k, num_ops).cuda(), requires_grad=True)
        self.alphas_reduce = Variable(4*torch.ones(k, num_ops).cuda()+1e-3 * torch.randn(k, num_ops).cuda(), requires_grad=True)
        self._arch_parameters = [
            self.alphas_normal,
            self.alphas_reduce,
        ]

    def arch_parameters(self):
        return self._arch_parameters

    def genotype(self):
        def _parse(weights):
            gene = []
            n = 2
            start = 0
            for i in range(self._steps):
                end = start + n   # 某个节点的链接边数量
                W = weights[start:end].copy()  # 取出并复制当前节点的所有链接边
                # 搜索策略：边搜索，保留具有最大混合权重的两条链接边。
                edges = sorted(range(i + 2),
                              # key=lambda x: -max(W[x][k] for k in range(len(W[x]))))[:2]
                               key=lambda x: -max(W[x][k] for k in range(len(W[x])) if k != PRIMITIVES.index('none')))[
                        :2]
                # 对于链接边，再搜索最大权重的操作
                for j in edges:
                    k_best = None
                    for k in range(len(W[j])):
                        if k != PRIMITIVES.index('none'):
                            if k_best is None or W[j][k] > W[j][k_best]:
                                k_best = k
                    # 保存对应链接边选择的操作
                    gene.append((PRIMITIVES[k_best], j))
                start = end
                n += 1
            return gene

        gene_normal = _parse(entmax15(self.alphas_normal, dim=-1, T=self.temperature).data.cpu().numpy())
        gene_reduce = _parse(entmax15(self.alphas_reduce, dim=-1, T=self.temperature).data.cpu().numpy())

        # self._steps是待选节点总数，multiplier是当前已搜索节点数，
        concat = range(2 + self._steps - self._multiplier, self._steps + 2)     # 计算被链接的中间节点的序号
        genotype = Genotype(
            normal=gene_normal, normal_concat=concat,
            reduce=gene_reduce, reduce_concat=concat
        )
        return genotype
    # 生成随机的架构

    def genotype_random_all(self):
        def _parse(weights):
            gene = []
            n = 2
            start = 0
            for i in range(self._steps):
                end = start + n
                W = weights[start:end].copy()  # 当前节点的所有入边

                # 随机选出2条入边
                edges = list(range(i + 2))
                random.shuffle(edges)
                edges = edges[:2]

                for j in edges:
                    op_weights = W[j]
                    # 排除 'none' 操作
                    valid_ops = [(k, op_weights[k]) for k in range(len(op_weights)) if k != PRIMITIVES.index('none')]
                    # 选出 top-3 权重操作
                    top3_ops = sorted(valid_ops, key=lambda x: -x[1])[:3]
                    # 随机选一个
                    k_choice = random.choice(top3_ops)[0]
                    # 保存 (操作名, 边的来源节点编号)
                    gene.append((PRIMITIVES[k_choice], j))

                start = end
                n += 1

            return gene

        gene_normal = _parse(entmax15(self.alphas_normal, dim=-1, T=self.temperature).data.cpu().numpy())
        gene_reduce = _parse(entmax15(self.alphas_reduce, dim=-1, T=self.temperature).data.cpu().numpy())

        concat = range(2 + self._steps - self._multiplier, self._steps + 2)
        genotype = Genotype(
            normal=gene_normal, normal_concat=concat,
            reduce=gene_reduce, reduce_concat=concat
        )
        return genotype

    def genotype_random_edge(self):

        def _parse_random(weights):
            gene = []
            n = 2
            start = 0
            for i in range(self._steps):
                end = start + n
                W = weights[start:end].copy()  # 当前节点所有入边
                # 和 DARTS 相同，选择两条最强的入边
                edges = sorted(range(i + 2),
                               # key=lambda x: -max(W[x][k] for k in range(len(W[x]))))[:2]
                               key=lambda x: -max(W[x][k] for k in range(len(W[x])) if k != PRIMITIVES.index('none')))[
                        :2]
                # 对这两条边随机选择操作（非 'none'）
                for j in edges:
                    op_weights = W[j]
                    valid_ops = [k for k in range(len(op_weights)) if k != PRIMITIVES.index('none')]
                    k_choice = random.choice(valid_ops)
                    gene.append((PRIMITIVES[k_choice], j))
                start = end
                n += 1

            return gene

        gene_normal = _parse_random(entmax15(self.alphas_normal, dim=-1, T=self.temperature).data.cpu().numpy())
        gene_reduce = _parse_random(entmax15(self.alphas_reduce, dim=-1, T=self.temperature).data.cpu().numpy())

        concat = range(2 + self._steps - self._multiplier, self._steps + 2)
        genotype = Genotype(
            normal=gene_normal, normal_concat=concat,
            reduce=gene_reduce, reduce_concat=concat
        )
        return genotype

    def genotype_to_alpha_mask(self, genotype, primitives=PRIMITIVES):
        """
        将 genotype 转换为与 alphas 相同 shape 的 mask，选中操作为 1，其余为 0。
        """
        steps = self._steps
        k = sum(1 for i in range(steps) for j in range(2 + i))  # 边数
        num_ops = len(primitives)
        mask = torch.zeros(k, num_ops).cuda()

        edge_count = 0
        offset = 0
        for i in range(steps):
            for j in range(i + 2):
                # 在当前 edge 上，查找 genotype 中是否包含它
                for op_name, from_node in genotype[offset:offset + 2]:  # 2条边
                    if from_node == j:
                        op_idx = primitives.index(op_name)
                        mask[edge_count][op_idx] = 1.0
                edge_count += 1
            offset += 2
        return mask