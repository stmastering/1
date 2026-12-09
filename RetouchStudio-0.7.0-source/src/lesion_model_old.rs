//! Learned lesion scorer (logistic regression on multi-scale DoG features + ReLU parts),
//! trained on the user's own before/after retouching pairs. Held-out AUC ~0.95.
//! Feature layout: 9 DoG (sigma in SIG x channel R,G,B; DoG = blur(s)-blur(3s)), then blur(Y,15), blur(R-G,15), then max(d,0) x9, max(-d,0) x9.
pub const SIG: [f32; 3] = [1.2, 2.5, 5.0];
pub const W: [f32; 29] = [27.44402, -49.30346, 21.12308, -46.24791, 89.33282, -43.95776, 51.94337, -124.84071, 48.95179, 5.16808, 12.40259, 47.61674, -55.20560, 38.33698, -83.90506, 120.35681, 12.46272, -46.08702, -93.15020, 117.65096, -21.93909, 69.46291, -13.38442, 45.25153, -113.47255, 104.94960, -117.22034, 180.00964, -39.86575];
pub const BIAS: f32 = -7.42505;
