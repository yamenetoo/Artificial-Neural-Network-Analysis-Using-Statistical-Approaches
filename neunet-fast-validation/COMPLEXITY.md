# Complexity and scope

Let n be observations, p trainable parameters, K tested units, B outer draws, L inner draws per outer draw, J Hessian-vector iterations per unit, C_fit the cost of one fit, C_eval the cost of extracting all sensitivity estimates and studentizers for one fitted model, C_H the cost of one Hessian-vector product, and C_s the cost of obtaining one observation score vector. These are operation-cost symbols, not measured runtimes.

## Exact and influence-function resampling

- Exact single bootstrap: B refits and B evaluations, cost O(B(C_fit+C_eval)), excluding original fit/evaluation.
- Exact nested double bootstrap: B outer refits plus BL inner refits, cost O(B(1+L)(C_fit+C_eval)), for an implementation evaluating every replicate. With B=1000, L=200 this is 201,000 refits; 200,000 inner refits alone. No assumption of equal runtime per fit is needed to count calls.
- Dense single-level IFB: original fit; score extraction O(n C_s); K Hessian solves O(K J C_H); explicit dense projection O(n K p); resampling O(B n K) with shared weights, plus construction of gradient targets/studentizers and sorting O(K log K). The gradient-target extraction cost is architecture dependent and must be included separately. Dense score storage is O(np), influence storage O(nK), plus model/solver storage; block size b and draw batch m can reduce selected working buffers, for example influence-score storage to O(nb) and resampling output storage to O(mb), when the corresponding blocks are processed separately, but do not remove projection arithmetic. Streaming may require repeated passes over data. No unconditional IFB speedup follows: it depends on p, K, solver cost, and C_fit. Nested IFB additionally needs inner resampling, and its cost depends on whether scores/studentizers are recomputed. It is not automatically second-order accurate.
- This package's diagonal synthetic head: fits and influence scores require O(nK) arithmetic and memory, because each parameter couples to only one output. A dense weight-by-score matrix multiplication costs O(BnK). For batch m, the extra resampling workspace is O(mn+mK) plus O(K) counts. This implementation keeps several O(nK) arrays, so the constants matter. Actual GPU/CPU measurements cannot be extrapolated to a general Hessian or full-network inference.

## Monte Carlo resolution and BY

For K tests, harmonic number H_K, target FDR alpha, rank r, the BY threshold is alpha*r/(K*H_K). Add-one p-values have floor 1/(B+1), so a nonempty rejection set needs r >= ceil(K*H_K/(alpha*(B+1))). At K=2000, alpha=.05, B=1000, this is 327; with only 200 alternatives, a nonempty set has FDP >=127/327. At B=4999 the minimum rank is 66. This is a numerical feasibility condition, not a guarantee of discoveries or error control.

## What the fast protocol can and cannot establish

The oracle audit directly measures FDR, power, marginal Type I error, boundary Type I error, bias, RMSE and marginal coverage in its defined statistical model. Scaling measurements test wall time and memory as K changes under a fixed n and B, not asymptotic complexity for all neural networks. The analytical bounds explain why exact nested refitting of large networks is computationally demanding; they are not experimental evidence for the original benchmark results. Large-model validation, full-network Hessian solves, second-order accuracy, minimax performance outside the specified model, and deep pruning/merging effectiveness are not tested by this fast edition. Report them as outside the completed empirical scope, not as verified.
