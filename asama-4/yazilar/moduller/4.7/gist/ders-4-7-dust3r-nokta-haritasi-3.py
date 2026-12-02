    # (a) Procrustes: X11 -> X12, ağırlık C11 * C12 (DUST3R §3.3)
    s, R_p, t_p = procrustes(X11.reshape(-1, 3), X12.reshape(-1, 3), (C11 * C12).ravel())
    eR_p, et_p = aci_R(R_p.T @ R_gt), aci_v(t_p, t_gt)
    print(f"(a) Procrustes: s = {s:.4f}, dönme {aci_R(R_p):.3f} der; dönme hatası {eR_p:.3f} der, "
          f"öteleme yönü hatası {et_p:.2f} der")
    # (b) PnP-RANSAC: X21 (kamera 1 çerçevesinde) ile görüntü 2'nin pikselleri, odak f2
    K2 = np.array([[f2, 0, W / 2], [0, f2, H / 2], [0, 0, 1]])
    maske = C21 > 3
    piks = np.stack([x, y], -1).astype(np.float64)
    tamam, rvec, tvec, ic = cv2.solvePnPRansac(X21[maske], piks[maske], K2, None, iterationsCount=100,
                                               reprojectionError=5.0, flags=cv2.SOLVEPNP_SQPNP)
    R_n = cv2.Rodrigues(rvec)[0]
