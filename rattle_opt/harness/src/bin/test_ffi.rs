use ndarray::Array1;

extern "C" {
    fn ndarray_rattle_dot_f64_base(
        xs_ptr: *const f64,
        xs_len: usize,
        ys_ptr: *const f64,
        ys_len: usize,
        n: usize,
    ) -> f64;
    fn ndarray_rattle_dot_f64_opt(
        xs_ptr: *const f64,
        xs_len: usize,
        ys_ptr: *const f64,
        ys_len: usize,
        n: usize,
    ) -> f64;
    fn ndarray_rattle_dot4_f64_opt(
        xs_ptr: *const f64,
        xs_len: usize,
        ys_ptr: *const f64,
        ys_len: usize,
    ) -> f64;
    fn ndarray_rattle_dot_f32_base(
        xs_ptr: *const f32,
        xs_len: usize,
        ys_ptr: *const f32,
        ys_len: usize,
        n: usize,
    ) -> f32;
    fn ndarray_rattle_dot_f32_opt(
        xs_ptr: *const f32,
        xs_len: usize,
        ys_ptr: *const f32,
        ys_len: usize,
        n: usize,
    ) -> f32;
}

fn gen_f64_pair(n: usize, seed: u64, mode: u32) -> (Vec<f64>, Vec<f64>) {
    let mut s = seed ^ 0x9e3779b97f4a7c15u64;
    let mut next_u64 = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let (x, y) = match mode {
            0 => (
                (next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0,
                (next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0,
            ),
            1 => {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                let a = sign * (1e6 + (i as f64) * 0.125);
                let b = (1.0 + ((i % 17) as f64) * 0.03125) * if i % 3 == 0 { -1.0 } else { 1.0 };
                (a, b)
            }
            2 => (
                ((i as i64 % 19) - 9) as f64 * 0.25,
                (((i * 7) as i64 % 23) - 11) as f64 * 0.125,
            ),
            _ => {
                let exp = ((next_u64() % 20) as i32) - 10;
                let scale = 2.0f64.powi(exp);
                (
                    ((next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0) * scale,
                    ((next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0) * scale,
                )
            }
        };
        xs.push(x);
        ys.push(y);
    }
    (xs, ys)
}

fn main() {
    let lengths = [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 95,
        127, 128, 129, 255, 256, 257, 1000, 1024, 4096,
    ];

    let mut max_rel_f64 = 0.0f64;
    let mut max_rel_f32 = 0.0f64;
    let mut f64_base_exact_matches = 0usize;
    let mut f32_base_exact_matches = 0usize;
    let mut total_cases = 0usize;

    for &n in &lengths {
        for mode in 0u32..4 {
            total_cases += 1;
            let (xs, ys) = gen_f64_pair(n, 0x1234_5678 + (n as u64) * 31 + mode as u64, mode);
            let nd = Array1::from_vec(xs.clone()).dot(&Array1::from_vec(ys.clone()));
            let rb = unsafe {
                ndarray_rattle_dot_f64_base(xs.as_ptr(), xs.len(), ys.as_ptr(), ys.len(), n)
            };
            let ro = unsafe {
                ndarray_rattle_dot_f64_opt(xs.as_ptr(), xs.len(), ys.as_ptr(), ys.len(), n)
            };

            if nd.to_bits() == rb.to_bits() {
                f64_base_exact_matches += 1;
            }
            let denom = xs.iter().zip(&ys).map(|(x, y)| (x * y).abs()).sum::<f64>().max(1.0);
            let rel_ro = (ro - rb).abs() / denom;
            let rel_nd = (nd - ro).abs() / denom;
            assert!(
                rel_ro <= 1e-13,
                "f64 rattle_opt vs rattle_base drift at n={} mode={}: rb={} ro={} rel={}",
                n,
                mode,
                rb,
                ro,
                rel_ro
            );
            assert!(
                rel_nd <= 1e-13,
                "f64 ndarray vs rattle_opt drift at n={} mode={}: nd={} ro={} rel={}",
                n,
                mode,
                nd,
                ro,
                rel_nd
            );
            if mode == 2 {
                assert_eq!(ro.to_bits(), rb.to_bits(), "exact dyadic f64 mismatch at n={}", n);
                assert_eq!(nd.to_bits(), ro.to_bits(), "exact dyadic f64 ndarray mismatch at n={}", n);
            }
            if n == 4 {
                let d4 = unsafe {
                    ndarray_rattle_dot4_f64_opt(xs.as_ptr(), xs.len(), ys.as_ptr(), ys.len())
                };
                assert!((d4 - ro).abs() / denom <= 1e-14);
            }
            max_rel_f64 = max_rel_f64.max(rel_ro).max(rel_nd);

            // f32
            let (xs64, ys64) = gen_f64_pair(n, 0x8765_4321 + (n as u64) * 37 + mode as u64, mode);
            let xs32: Vec<f32> = xs64.iter().map(|&v| v as f32).collect();
            let ys32: Vec<f32> = ys64.iter().map(|&v| v as f32).collect();
            let nd32 = Array1::from_vec(xs32.clone()).dot(&Array1::from_vec(ys32.clone()));
            let rb32 = unsafe {
                ndarray_rattle_dot_f32_base(xs32.as_ptr(), xs32.len(), ys32.as_ptr(), ys32.len(), n)
            };
            let ro32 = unsafe {
                ndarray_rattle_dot_f32_opt(xs32.as_ptr(), xs32.len(), ys32.as_ptr(), ys32.len(), n)
            };
            if nd32.to_bits() == rb32.to_bits() {
                f32_base_exact_matches += 1;
            }
            let denom32 = xs32
                .iter()
                .zip(&ys32)
                .map(|(&x, &y)| ((x as f64) * (y as f64)).abs())
                .sum::<f64>()
                .max(1.0);
            let rel32_ro = ((ro32 as f64) - (rb32 as f64)).abs() / denom32;
            let rel32_nd = ((nd32 as f64) - (ro32 as f64)).abs() / denom32;
            assert!(
                rel32_ro <= 1e-5,
                "f32 rattle_opt vs rattle_base drift at n={} mode={}: rb={} ro={} rel={}",
                n,
                mode,
                rb32,
                ro32,
                rel32_ro
            );
            assert!(
                rel32_nd <= 1e-5,
                "f32 ndarray vs rattle_opt drift at n={} mode={}: nd={} ro={} rel={}",
                n,
                mode,
                nd32,
                ro32,
                rel32_nd
            );
            if mode == 2 {
                assert_eq!(ro32.to_bits(), rb32.to_bits(), "exact dyadic f32 mismatch at n={}", n);
                assert_eq!(nd32.to_bits(), ro32.to_bits(), "exact dyadic f32 ndarray mismatch at n={}", n);
            }
            max_rel_f32 = max_rel_f32.max(rel32_ro).max(rel32_nd);
        }
    }

    println!(
        "PASS test_ffi ({} cases each f64/f32): f64 base-vs-ndarray exact={}/{}, max_rel={:.3e}; f32 base-vs-ndarray exact={}/{}, max_rel={:.3e}",
        total_cases, f64_base_exact_matches, total_cases, max_rel_f64, f32_base_exact_matches, total_cases, max_rel_f32
    );
}
