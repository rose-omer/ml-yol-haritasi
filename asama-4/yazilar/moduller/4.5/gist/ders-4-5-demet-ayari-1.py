// Ceres iskeleti (C++) — bu makinede derlenmedi; yapıyı göstermek için.
struct YenidenIzdusum {
  YenidenIzdusum(double u, double v) : u(u), v(v) {}
  template <typename T>
  bool operator()(const T* kamera, const T* nokta, T* r) const {
    T p[3];
    ceres::AngleAxisRotatePoint(kamera, nokta, p);    // R X (eksen-açı ile)
    p[0] += kamera[3]; p[1] += kamera[4]; p[2] += kamera[5];   // + t
    r[0] = T(600.0) * p[0] / p[2] + T(320.0) - T(u);   // f_x X/Z + c_x − u
    r[1] = T(600.0) * p[1] / p[2] + T(240.0) - T(v);
    return true;
  }
  double u, v;
};
// her gözlem k için: 2 artık, 6 kamera, 3 nokta parametresi
problem.AddResidualBlock(
    new ceres::AutoDiffCostFunction<YenidenIzdusum, 2, 6, 3>(new YenidenIzdusum(u[k], v[k])),
    new ceres::CauchyLoss(2.0), kamera[ci[k]], nokta[pi[k]]);
problem.SetParameterBlockConstant(kamera[0]);                                  // ayar: ilk kamera
problem.SetManifold(kamera[1], new ceres::SubsetManifold(6, {3 + k_olcek}));   // ayar: ölçek
options.linear_solver_type = ceres::SPARSE_SCHUR;
ceres::Solve(options, &problem, &ozet);
