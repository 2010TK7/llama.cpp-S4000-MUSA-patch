import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def q6k_gemv(N, K, n, block_N=128, block_K=32, threads=128):
    blocks = (N * K) // 256

    @T.prim_func
    def kernel(
        QL: T.Tensor((blocks, 128), "uint8"),
        QH: T.Tensor((blocks, 64), "uint8"),
        Scales: T.Tensor((blocks, 16), "int8"),
        D: T.Tensor((blocks,), "float16"),
        A: T.Tensor((16, K), "float16"),
        C: T.Tensor((N, 16), "float"),
    ):
        with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bn:
            A_shared = T.alloc_shared((16, block_K), "float16")
            B_deq = T.alloc_fragment((block_N, block_K), "float16")
            Ct_local = T.alloc_fragment((block_N, 16), "float")
            T.clear(Ct_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[0, ko * block_K], A_shared)
                for i, j in T.Parallel(block_N, block_K):
                    row = bn * block_N + i
                    block = row * (K // 256) + (ko * block_K + j) // 256
                    r = (ko * block_K + j) % 256
                    half = r // 128
                    il = r % 128
                    part = il // 32
                    sub = il % 32
                    ql = QL[block, half * 64 + sub + T.if_then_else((part == 1) | (part == 3), 32, 0)]
                    qh = QH[block, half * 32 + sub]
                    q = ((ql >> (4 * (part // 2))) & 15) | (((qh >> (2 * part)) & 3) << 4)
                    scale = Scales[block, half * 8 + sub // 16 + 2 * part]
                    B_deq[i, j] = D[block] * scale * (q - 32)
                T.gemm(B_deq, A_shared, Ct_local, transpose_B=True)
            T.copy(Ct_local, C[bn * block_N, 0])

    return kernel


def iq4_value(q):
    values = [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
              1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0]
    result = values[-1]
    for index in range(14, -1, -1):
        result = T.if_then_else(q == index, values[index], result)
    return result


@tilelang.jit(out_idx=[-1])
def iq4xs_gemv(N, K, n, block_N=128, block_K=32, threads=128):
    blocks = (N * K) // 256

    @T.prim_func
    def kernel(
        D: T.Tensor((blocks,), "float16"),
        ScalesH: T.Tensor((blocks,), "uint16"),
        ScalesL: T.Tensor((blocks, 4), "uint8"),
        QS: T.Tensor((blocks, 128), "uint8"),
        Values: T.Tensor((16,), "float16"),
        A: T.Tensor((16, K), "float16"),
        C: T.Tensor((N, 16), "float"),
    ):
        with T.Kernel(T.ceildiv(N, block_N), n, threads=threads) as (bn, col):
            A_shared = T.alloc_shared((16, block_K), "float16")
            B_deq = T.alloc_fragment((block_N, block_K), "float")
            Ct_local = T.alloc_fragment((block_N,), "float")
            T.clear(Ct_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[0, ko * block_K], A_shared)
                for i, j in T.Parallel(block_N, block_K):
                    row = bn * block_N + i
                    block = row * (K // 256) + (ko * block_K + j) // 256
                    r = (ko * block_K + j) % 256
                    ib = r // 32
                    jj = r % 32
                    qs = QS[block, ib * 16 + jj % 16]
                    nibble = (qs >> (4 * (jj // 16))) & 15
                    sl = ScalesL[block, ib // 2]
                    sh = ScalesH[block]
                    ls = ((sl >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)
                    B_deq[i, j] = D[block] * (ls - 32) * Values[nibble]
                for i, j in T.Parallel(block_N, block_K):
                    B_deq[i, j] *= A_shared[col, j]
                T.reduce_sum(B_deq, Ct_local, dim=1, clear=False)
            for i in T.Parallel(block_N):
                C[bn * block_N + i, col] = Ct_local[i]

    return kernel
