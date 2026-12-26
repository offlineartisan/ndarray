use ndarray::linalg::general_mat_vec_mul;
use ndarray::{Array1, Array2};
use std::hint::black_box;
use std::time::Instant;

#[cfg(feature = "ffi")]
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

fn gen_f64(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed ^ 0x9e3779b97f4a7c15u64;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s as f64 / u64::MAX as f64) * 2.0 - 1.0
        })
        .collect()
}

fn gen_f32(n: usize, seed: u64) -> Vec<f32> {
    gen_f64(n, seed).into_iter().map(|v| v as f32).collect()
}

fn bench_ns<F: FnMut() -> f64>(iters: usize, rounds: usize, mut f: F) -> f64 {
    // Warmup
    for _ in 0..3 {
        let mut acc = 0.0;
        for _ in 0..iters {
            acc += f();
        }
        black_box(acc);
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        let mut acc = 0.0;
        for _ in 0..iters {
            acc += f();
        }
        black_box(acc);
        let dt = t0.elapsed().as_nanos() as f64 / iters as f64;
        samples.push(dt);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[rounds / 2]
}

fn main() {
    let rounds = 25usize;
    let sizes = [
        (16usize, 200_000usize),
        (64, 100_000),
        (256, 40_000),
        (1024, 10_000),
        (4096, 3_000),
        (16384, 800),
    ];

    println!("# f64 1D dot (median ns/call, {} rounds, taskset -c 0)", rounds);
    for &(n, iters) in &sizes {
        let xs = Array1::from_vec(gen_f64(n, 100 + n as u64));
        let ys = Array1::from_vec(gen_f64(n, 200 + n as u64));
        let nd_ns = bench_ns(iters, rounds, || black_box(&xs).dot(black_box(&ys)));
        #[cfg(feature = "ffi")]
        {
            let xsl = xs.as_slice().unwrap();
            let ysl = ys.as_slice().unwrap();
            let base_ns = bench_ns(iters, rounds, || unsafe {
                ndarray_rattle_dot_f64_base(
                    black_box(xsl.as_ptr()),
                    xsl.len(),
                    black_box(ysl.as_ptr()),
                    ysl.len(),
                    n,
                )
            });
            let opt_ns = bench_ns(iters, rounds, || unsafe {
                ndarray_rattle_dot_f64_opt(
                    black_box(xsl.as_ptr()),
                    xsl.len(),
                    black_box(ysl.as_ptr()),
                    ysl.len(),
                    n,
                )
            });
            println!(
                "dot_f64 n={:5}  ndarray={:8.2} ns  rattle_base={:8.2} ns  rattle_opt={:8.2} ns",
                n, nd_ns, base_ns, opt_ns
            );
        }
        #[cfg(not(feature = "ffi"))]
        println!("dot_f64 n={:5}  ndarray={:8.2} ns", n, nd_ns);
    }

    println!("# f32 1D dot (median ns/call, {} rounds, taskset -c 0)", rounds);
    for &(n, iters) in &sizes {
        let xs = Array1::from_vec(gen_f32(n, 300 + n as u64));
        let ys = Array1::from_vec(gen_f32(n, 400 + n as u64));
        let nd_ns = bench_ns(iters, rounds, || black_box(&xs).dot(black_box(&ys)) as f64);
        #[cfg(feature = "ffi")]
        {
            let xsl = xs.as_slice().unwrap();
            let ysl = ys.as_slice().unwrap();
            let base_ns = bench_ns(iters, rounds, || unsafe {
                ndarray_rattle_dot_f32_base(
                    black_box(xsl.as_ptr()),
                    xsl.len(),
                    black_box(ysl.as_ptr()),
                    ysl.len(),
                    n,
                ) as f64
            });
            let opt_ns = bench_ns(iters, rounds, || unsafe {
                ndarray_rattle_dot_f32_opt(
                    black_box(xsl.as_ptr()),
                    xsl.len(),
                    black_box(ysl.as_ptr()),
                    ysl.len(),
                    n,
                ) as f64
            });
            println!(
                "dot_f32 n={:5}  ndarray={:8.2} ns  rattle_base={:8.2} ns  rattle_opt={:8.2} ns",
                n, nd_ns, base_ns, opt_ns
            );
        }
        #[cfg(not(feature = "ffi"))]
        println!("dot_f32 n={:5}  ndarray={:8.2} ns", n, nd_ns);
    }

    // GEMV workload (default non-BLAS calls unrolled_dot per row)
    println!("# GEMV f64 & f32 (median us/call, {} rounds, taskset -c 0)", rounds);
    for &(m, k, iters) in &[(64usize, 64usize, 2_000usize), (256, 256, 200), (512, 512, 50)] {
        let a64 = Array2::from_shape_vec((m, k), gen_f64(m * k, 500 + m as u64)).unwrap();
        let x64 = Array1::from_vec(gen_f64(k, 600 + k as u64));
        let mut y64 = Array1::<f64>::zeros(m);
        let ns64 = bench_ns(iters, rounds, || {
            general_mat_vec_mul(1.0, black_box(&a64), black_box(&x64), 0.0, &mut y64);
            black_box(y64[0])
        });
        let a32 = Array2::from_shape_vec((m, k), gen_f32(m * k, 700 + m as u64)).unwrap();
        let x32 = Array1::from_vec(gen_f32(k, 800 + k as u64));
        let mut y32 = Array1::<f32>::zeros(m);
        let ns32 = bench_ns(iters, rounds, || {
            general_mat_vec_mul(1.0, black_box(&a32), black_box(&x32), 0.0, &mut y32);
            black_box(y32[0]) as f64
        });
        println!(
            "gemv {:3}x{:3}  f64={:8.3} us  f32={:8.3} us",
            m,
            k,
            ns64 / 1000.0,
            ns32 / 1000.0
        );
    }
}
