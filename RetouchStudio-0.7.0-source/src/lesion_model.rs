//! Learned multi-scale lesion scorer. The 0.6.1 prior was recalibrated on 17
//! local before/after pairs, with five other photographs held out. Pair-derived
//! labels describe local edits, not clinical acne classes.
//! Feature layout: 9 DoG (sigma in SIG x channel R,G,B; DoG = blur(s)-blur(3s)), then blur(Y,15), blur(R-G,15), then max(d,0) x9, max(-d,0) x9.
pub const SIG: [f32; 3] = [1.2, 2.5, 5.0];
pub const W: [f32; 29] = [19.815072, -10.624529, -7.483677, -22.777078, 16.753209, -3.615027, 37.112112, -42.546621, -9.926037, 2.409129, 5.492748, 15.054326, 7.722831, 5.078000, -56.699655, 50.615722, 57.972259, -48.390682, 22.005572, 17.985959, -27.682040, 32.318413, 27.765179, 6.951986, -3.073707, 43.257766, -101.682897, 109.223964, 5.210831];
pub const BIAS: f32 = -4.352961;
