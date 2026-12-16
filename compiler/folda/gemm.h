#pragma once
// Row-major FP32. Strides count floats. Operands and output must not overlap.
// Bind each immutable B to a plan. A plan permits one call at a time.
extern "C" {
struct FoldaGemm;
int folda_sme_lanes();
FoldaGemm *folda_pack(int m, int n, int k, int tb, const float *b, int ldb);
void folda_free(FoldaGemm *plan);
// The first 'matrix' workers use SME. A mixed team assigns 'parts' leading
// tiles to SME, the remainder to NEON. 0 and 1 enumerate tiles in row and
// column order. 2 packs A by worker (SME only). 3 uses a shared tile queue.
// The last two schedules ignore parts.
int folda_execute(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc,
                  float alpha, float beta, int workers, int matrix, int axis, int parts);
// Frozen equal-width linear heads. scratch [M,R*D], decoder [Q,R],
// bias [Q,D] and contiguous output [Q,M,D]. Disjoint from the input.
int folda_heads(FoldaGemm *plan, const float *x, float *scratch, float *output,
                int q, int d, const double *decoder, const float *bias,
                int workers, int matrix, int axis, int parts);
// Packed weights only. The calling graph owns one arena shared across
// sequential calls. Axis 4 streams row panels through private worker slices.
FoldaGemm *folda_bank(int m,int n,int k,const float *weight);
int folda_arena(FoldaGemm *plan,const float *x,float *workspace,long long elements,
                float *output,int q,int d,const double *decoder,const float *bias,
                int workers,int matrix,int axis,int parts);
// Process a shorter row tile against the same packed B; one worker.
int folda_prefix(FoldaGemm *plan, int rows, int n, int k, const float *a, float *c);
// Replace the packed right operand (or allocate it when *plan is null).
// Consume any top-left K x N prefix, retaining the original panel pitch.
// Use this pair together, with one owner per plan. Release with folda_free.
// A failed repack invalidates the old panels and clears *plan.
int folda_repack(FoldaGemm **plan,int n,int k,int tb,const float *b,int ldb);
int folda_rectangle(FoldaGemm *plan,int rows,int n,int k,const float *a,float *c);
// Dynamic B, single worker, per-thread reusable storage. engine -1 auto, 0 NEON, 1 SME.
int folda_mm(int m, int n, int k, int ta, int tb, const float *a, int lda,
             const float *b, int ldb, float *c, int ldc, float alpha, float beta, int engine);
}
int folda_streaming_width();
void folda_outer(int k, const float *a, const float *b, float *c, int ldc);
