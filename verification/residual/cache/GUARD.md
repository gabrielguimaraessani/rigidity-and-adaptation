# A certified lookup for a bounded input region

This experiment uses all 1,797 known Digits pixel arrays as prototype keys, including the 360 test centers. It asks where a cached teacher class is valid on an entire continuous box. No class labels from the dataset are used. The coverage measures a dictionary of known inputs. It gives no rate for new images.

The teacher receives a continuous vector in [0,1]^64. The 17-level grid is used only to retrieve a candidate certificate. A verified hit supplies the unique winner of the real-valued teacher with the stored binary32 coefficients interpreted exactly. A miss, a failed containment test or an unknown key calls for the reference evaluation. A floating-point implementation of that reference requires its own rounding analysis to guarantee exact class decisions near ties.

## Results

Boxes use coordinate radius 1/den around the normalized center, clipped to the unit cube. Each row uses 20 teachers. The safe counts in the first two rows include a final independent refinement when indicated.

| Radius | Constant among 35,940 | Proven nonconstant | Constant among 7,200 test boxes | Proven nonconstant in test boxes |
|---|---:|---:|---:|---:|
| 1/128 | 35,811 | 129 | 7,195 | 5 |
| 1/64 | 35,591 | 349 | 7,180 | 20 |
| 1/32 | at least 32,054 | not searched here | at least 6,349 | not searched here |
| 1/16 | at least 13,888 | not searched here | at least 2,886 | not searched here |

The 1/128 and 1/64 rows partition their respective sets. In every nonconstant box the verification supplies two points with different unique winners. These pairs need not agree under a given projection. The optional overlap test concerns separate witnesses of identical projected inputs.

## Reproduction

Use Python 3.12, NumPy and scikit-learn, with ordinary IEEE binary64 operations, round-to-nearest and Python assertions enabled. From this directory, run the following in a working copy. The argument names the directory containing 20 teacher NPZ files and indices.npz.

    OPENBLAS_NUM_THREADS=1 python -B guard.py ../arrays
    OPENBLAS_NUM_THREADS=1 python -B complete.py ../arrays

Both accept --out DIRECTORY. Run them in the indicated order with the same output directory. The optional third check takes the pairs.csv from the separate one-crossing archive and requires pandas.

    python -B overlap.py /path/to/one-crossing/output/pairs.csv

The rows of coverage.csv give the cache counters by teacher and radius. The direct columns show the first affine test. Remaining cases receive monotonicity refinement at the two smallest radii. The certified columns include valid larger boxes. The additional proof in complete.csv certifies three further constant boxes at 1/64 outside the test subset. The cache deliberately retains its previous smaller radius for those three keys. The test_status.csv file records individual test cases. Negative witnesses in different_labels.csv compare a stored center against a second point with integer coordinates divided by 256.

## Lookup format

The fixed dictionary guard.bin stores 1,797 records of 60 bytes, sorted lexicographically by 40-byte key. Each key is the little-endian encoding of the integer formed by accumulating n = 32 n + pixel for each of 64 row-major pixel values from left to right, starting at zero. Slots follow the lexicographic order of the teacher filenames in coverage.csv. Each one-byte entry is 255 for a miss or 10 times the radius code plus the top class. Codes 0,1,2,3 denote inverse radii 16,32,64,128. The shared raw table is 107,820 bytes, excluding runtime indexing, evaluation code and fallback weights. One teacher with independent keys would occupy 73,677 raw bytes.

The function lookup rounds the input times 16 to locate a candidate key, checks the complete key, then tests all 64 coordinates against its dyadic endpoints. The caller may also propose any key, provided membership is checked against that exact rectangle. For radii below 1/32 every element rounds to its generating key. At radius 1/32 a nearest-key tie may cause a safe miss. At 1/16 a different key may be retrieved even within a certified box. The counts refer to certified regions, not guaranteed cache hits under every indexing rule.

## Affine test

For a box with midpoint m and half-width vector h, write each affine argument as z_j + w_j·u with |u_i| ≤ h_i and r_j = Σ_i |w_ij| h_i. Choose any scalar slope s_j, here a rounded secant. The residual of f_j(z_j+t) − s_j t on [−r_j,r_j] is enclosed by its sampled minimum and maximum padded by M_j r_j²/(2N²), using N = 32 equal cells and an absolute second-derivative bound M_j. The interpolation remainder follows from the one-dimensional linear interpolation error.

For each contrast between candidate y and rival k set v_j = V_jy − V_jk. If the residual interval is [L_j,U_j], the contrast has lower bound

    d_y − d_k + Σ_j min(v_j L_j, v_j U_j) − Σ_i h_i |Σ_j w_ij v_j s_j|.

The common perturbation is retained in the last sum. Positivity against all rivals proves a constant winner.

For f=P/(1+t²)^m the derivative numerator over the next power is (1+t²)P' − 2mtP. All derivative coefficients are generated in exact scaled integers. If the derivative numerator over power b is Σ c_k t^k, its absolute value after division by (1+t²)^b is bounded by Σ |c_k|/floor(sqrt(binomial(2b,k))). This follows by retaining the kth term of (1+t²)^(2b) before taking square roots. The code rounds these bounds upward.

## Monotonicity refinement

For a fixed rival the program interpolates each first derivative over 64 cells using a third-derivative bound. Summing signed derivative intervals bounds every partial derivative of the contrast. Whenever its sign is strict throughout the current box, the minimum occurs on the corresponding face. Fix that coordinate and recompute. A midpoint Taylor lower bound uses the common linear part and subtracts Σ |v_j| M_j r_j²/2. The final three cases use an affine lower bound with slopes given by the midpoints of the derivative intervals. Subdivision, if needed, covers the parent by both subboxes. A constant label is accepted only when every rival has been excluded. Negative witnesses are checked separately by evaluating both points with strict margins.

## Binary64 error budget

These are analytic enclosures under the stated floating-point model. The proof does not assume exact evaluation of the network by a deployment kernel.

* Weights W/2 and biases b/2 scale exactly by 2^44. Pixel box centers and widths are dyadic with denominator 256 or 512. The integer dot products have absolute sums below 2^62 by the checked coefficient bounds, so signed 64-bit integers suffice. Every univariate interval is checked to lie in [−8,8]. Derivative recurrences use the exact numerator scale 2^38. Their coefficient one-norms in real units are bounded successively by 96, 768, 7,680 and 92,160. The corresponding scaled integers and their intermediate sums fit signed 64-bit arithmetic.
* Let u=2^−53. Converting the exact midpoint and half-width, multiplying the half-width by a dyadic grid location, then adding gives absolute argument error below 10^−14. The first two derivative bounds above control its effect on values and slopes. For Horner evaluation and division by (1+t²)^4 or (1+t²)^5 the normalized sum of absolute terms is at most 96 or 768, since each normalized monomial has magnitude at most one. A relative operation allowance 64u/(1−64u) times that absolute sum covers Horner and the positive denominator, including its reciprocal. Combined with the argument error this gives less than 10^−10 per sample of either function. The slope is an arbitrary checked dyadic with magnitude at most 16. The linear residual and interpolation padding contribute less than a further 10^−10 per endpoint. The largest second- and third-derivative pads are bounded by 241 and 12 respectively, with r ≤ 1 in the refinement.
* For sums and products use the absolute term sum times 512u/(1−512u). This covers any ordinary ordering of the 128-term inner sums and the 64-term outer sums, without cancellation assumptions. Contrast coefficients are exact multiples of 2^−37 with magnitude at most 8. In the first test absolute term sums are below 700,000, including the shared slope support. For refinement the gradient intervals, their products and the Taylor test each have absolute term sum below 10 million, since |w_ij| ≤ 2, |f'| ≤ 768, r ≤ 1 and Σ h_i ≤ 1. Propagating the endpoint errors through the gradient sign test costs at most 4 × 10^−10 × 128 × 8 × 2. The final lower bounds are accurate to better than 10^−5, the strict safety allowance used for each decision. The pointwise negative witnesses use the same allowance. For those evaluations a 64-term dot product on inputs in [0,1] contributes at most 2 × 10^−12 in each argument, hence below 2 × 10^−6 in the final contrast after the first derivative bound and output weights.
