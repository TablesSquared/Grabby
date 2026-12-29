// [cheesecake] Same as kinematics.py: HarvestX mg400_common kinematics.hpp (Apache-2.0)
const L1X = 43.5, L2Z = 175, L3X = 175, L4X = 66, L4Z = -53, MARGIN = 1.05;
const DEG = Math.PI / 180;

export function ik(x, y, z, r) {
  const px = Math.hypot(x, y) - L4X - L1X, pz = z - L4Z;
  const v = (px ** 2 + pz ** 2 - L2Z ** 2 - L3X ** 2) / (2 * L2Z * L3X);
  if (!(v >= -1 && v <= 1)) return null;
  const j31 = Math.asin(v);
  const j2 = -(Math.atan2(pz, px) - Math.atan2(L2Z + L3X * Math.sin(j31), L3X * Math.cos(j31)));
  const j1 = Math.atan2(y, x) / DEG;
  const j4 = (((r - j1 + 180) % 360) + 360) % 360 - 180;
  return [j1, j2 / DEG, (j2 - j31) / DEG, j4];
}

export function reachable(x, y, z, r) {
  const j = ik(x, y, z, r);
  if (!j) return false;
  const [j1, j2, j3, j4] = j;
  const limits = [[j1, -160, 160], [j2, j3 > 0 ? -25 : -19, 85], [j3, -25, 105], [j4, -160, 160], [j3 - j2, -60, 60]];
  return limits.every(([v, lo, hi]) => v >= lo + MARGIN && v <= hi - MARGIN);
}
