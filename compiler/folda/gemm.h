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
// column order. 2 packs A by worker. 3 uses a shared tile queue. 5 assigns
// N panels to workers and walks M panels with B-stationary ownership.
// Axis 6 is a self-hosted packed GEMV path for M==1 or N==1. Workers split
// the long panel axis. M==1 stores A as a compact K vector; N==1 keeps the
// packed A panels. The unified price decides whether GEMV or a rectangular
// path wins. Axis 7 is the live row-major layout: it reads the caller A and
// the immutable B bound to the plan, writes the valid C rectangle, and skips
// 32-wide panel packing. The same price chooses live when packing cannot be
// amortized. Extra workers pay a team wakeup, so short work stays on one
// core unless the saved roof exceeds that cost. A bound plan caches the
// chosen schedule for later execute_auto calls with the same worker budget
// and lifecycle. The last schedules ignore parts.
int folda_choose_schedule(int m, int n, int k, int max_workers, int lifecycle,
                          int *workers, int *matrix, int *axis, int *parts);
int folda_choose_schedule_ex(int m, int n, int k, int max_workers, int lifecycle,
                             int *workers, int *matrix, int *axis, int *parts,
                             int *k_block);
// The extended selector also supplies the K-block used by folda_execute_auto.
int folda_execute_auto(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc,
                       float alpha, float beta, int max_workers, int lifecycle);
int folda_execute(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc,
                  float alpha, float beta, int workers, int matrix, int axis, int parts);
// Manual variant for validating or replaying a selected private K-block.
int folda_execute_kblock(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc,
                         float alpha, float beta, int workers, int matrix, int axis, int parts,
                         int k_block);
// Execute a banked plan with a bounded per-worker A-panel workspace. Axis 2
// streams row panels and reuses one workspace slice per worker.
int folda_execute_external(FoldaGemm *plan, int ta, const float *a, int lda, float *c, int ldc,
                           float alpha, float beta, int workers, int matrix, int axis,
                           int parts, float *workspace, long long elements);
int folda_execute_auto_external(FoldaGemm *plan, int ta, const float *a, int lda, float *c,
                                int ldc, float alpha, float beta, int max_workers,
                                int lifecycle, float *workspace, long long elements);
// Frozen equal-width linear heads. scratch [M,R*D], decoder [Q,R],
// bias [Q,D] and contiguous output [Q,M,D]. Disjoint from the input.
int folda_heads(FoldaGemm *plan, const float *x, float *scratch, float *output,
                int q, int d, const double *decoder, const float *bias,
                int workers, int matrix, int axis, int parts);
// Packed weights only. The calling graph owns one arena shared across
// sequential calls. Axis 4 streams row panels through private worker slices.
FoldaGemm *folda_bank(int m,int n,int k,const float *weight);
FoldaGemm *folda_bank_nn(int m,int n,int k,const float *b,int ldb);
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
extern "C" {
struct FoldaGemmF16;
int folda_f16_sme();
// Weight is contiguous FP16 [N,K]. The bank keeps pair-packed panels.
FoldaGemmF16 *folda_bank_f16(int m, int n, int k, const void *weight);
void folda_free_f16(FoldaGemmF16 *plan);
long long folda_f16_workspace_bytes(int m, int n, int k, int workers);
// X is FP16 [M,K], output is FP16 [Q,M,D]. Z stays FP32 in the workspace.
// The schedule is the same (workers, matrix, axis, parts) tuple priced by the
// graph model. Axis 2 owns row panels, axis 5 owns N panels, and axis 6 is
// the M=1 packed GEMV. parts is unused and must be zero.
int folda_arena_f16(FoldaGemmF16 *plan, const void *x, void *workspace, long long bytes,
                    void *output, int q, int d, const double *decoder, const float *bias,
                    int workers, int matrix, int axis, int parts);
// Runtime rows must be in 1..plan capacity. X is FP16 [rows,K], output is FP16 [rows,N].
// bias may be null. The packed bank keeps the capacity passed to folda_bank_f16.
int folda_linear_f16(FoldaGemmF16 *plan, int rows, const void *x, void *workspace,
                     long long bytes, void *output, const float *bias, int workers);
// Causal grouped-query attention. Q and output are FP16 [query_tokens, heads*dim].
// K and V are FP16 [kv_tokens, kv_heads*dim]. Mask is FP16 [query_tokens, kv_tokens].
// Scores and the online softmax stay in FP32. Query rows past the visible prefix
// are skipped from the mask. workers is the caller thread budget.
int folda_gqa_f16(int query_tokens, int kv_tokens, int heads, int kv_heads, int dim,
                  const void *query, const void *key, const void *value, const void *mask,
                  void *output, float scale, int workers);
}
int folda_streaming_width();
void folda_outer(int k, const float *a, const float *b, float *c, int ldc);
// Select a 1x1, 1x2, 2x1 or 2x2 ZA tile topology from the valid M/N tail.
void folda_outer_rect(int k, const float *a, const float *b, float *c, int ldc,
                      int rows, int cols);
// SME row-tail kernel. It computes only the requested rows of one full-width
// packed output panel and avoids the padded M-direction outer products.
void folda_outer_rows(int k, const float *a, const float *b, float *c, int ldc, int rows);
