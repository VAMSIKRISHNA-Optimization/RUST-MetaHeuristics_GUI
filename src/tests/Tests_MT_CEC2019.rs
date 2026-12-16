#[cfg(test)]
#[allow(non_snake_case)]
mod tests
{
    use std::fmt::Write as FmtWrite;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use crate::algorithm_structure::{BoundingStrategy, FitnessEvaluation, Optimize};
    use crate::algorithms::de_variants::{DE_Basic::DE, MPEDE::MPEDE, SHADE::SHADE};
    use crate::algorithms::pso_variants::PSO_Basic::PSO;
    use crate::algorithms::pso_variants::PSO_X::
    {
        Acceleration_Module, DNPP_Module, Inertia_Module, Model_Of_Influence,
        PSO_X, PSO_X_HyperParameters, Random_Matrix_Module, Topology_Module,
        Velocity_Clamping,
    };
    use crate::algorithms::sgo_variants::SGO_Basic::SGO;
    use crate::benchmarks::CEC2019::Cec2019;
    use crate::core::problem::Problem;

    /// Prints to the terminal AND appends the exact same text to the log buffer.
    macro_rules! tee
    {
        ($buf:expr, $($arg:tt)*) =>
        {{
            println!($($arg)*);
            writeln!($buf, $($arg)*).expect("Failed to append to log buffer");
        }};
    }

    /// Extracts the unqualified function name from a function item reference.
    fn get_fn_name<T>(_: &T) -> &'static str
    {
        std::any::type_name::<T>()
            .rsplit("::")
            .next()
            .unwrap_or("unknown_test")
    }
/// Returns `(DD-MMM-YYYY, hh-mm-ss-AM/PM)` in local system time (e.g. `16-Dec-2026`, `09-53-00-AM`).
    fn current_local_date_time() -> (String, String)
    {
        const MONTHS: [&str; 12] =
        [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ];

        let (year, month, day, hour24, min, sec) = get_local_ymdhms();

        let month_abbr = MONTHS[(month.saturating_sub(1) as usize).min(11)];
        let (hour12, am_pm) = match hour24
        {
            0       => (12, "AM"),
            1..=11  => (hour24, "AM"),
            12      => (12, "PM"),
            _       => (hour24 - 12, "PM"),
        };

        let date_str = format!("{:02}-{}-{:04}", day, month_abbr, year);
        let time_str = format!("{:02}-{:02}-{:02}-{}", hour12, min, sec, am_pm);
        (date_str, time_str)
    }

    #[cfg(windows)]
    fn get_local_ymdhms() -> (u16, u16, u16, u16, u16, u16)
    {
        #[repr(C)]
        struct SystemTimeWin
        {
            w_year: u16,
            w_month: u16,
            w_day_of_week: u16,
            w_day: u16,
            w_hour: u16,
            w_minute: u16,
            w_second: u16,
            w_milliseconds: u16,
        }

        unsafe extern "system"
        {
            fn GetLocalTime(lp_system_time: *mut SystemTimeWin);
        }

        let mut st = SystemTimeWin
        {
            w_year: 0,
            w_month: 0,
            w_day_of_week: 0,
            w_day: 0,
            w_hour: 0,
            w_minute: 0,
            w_second: 0,
            w_milliseconds: 0,
        };

        unsafe { GetLocalTime(&mut st); }
        (st.w_year, st.w_month, st.w_day, st.w_hour, st.w_minute, st.w_second)
    }

    #[cfg(not(windows))]
    fn get_local_ymdhms() -> (u16, u16, u16, u16, u16, u16)
    {
        // Fallback to IST (UTC+5:30 = 19,800s) on non-Windows targets
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
            + 19_800;

        let days   = (secs / 86_400) as i64;
        let rem    = secs % 86_400;
        let hour24 = (rem / 3_600) as u16;
        let min    = ((rem % 3_600) / 60) as u16;
        let sec    = (rem % 60) as u16;

        let z   = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = (z - era * 146_097) as u64;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let y   = (yoe as i64) + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp  = (5 * doy + 2) / 153;
        let d   = (doy - (153 * mp + 2) / 5 + 1) as u16;
        let m   = (if mp < 10 { mp + 3 } else { mp - 9 }) as u16;
        let y   = (if m <= 2 { y + 1 } else { y }) as u16;

        (y, m, d, hour24, min, sec)
    }

    /// Builds `Results/Testing/{file_stem}/{test_fn}/{DD-MMM-YYYY}/{hh-mm-ss-AM/PM}.txt`.
    fn prepare_log_file(source_file: &str, test_fn_name: &str) -> PathBuf
    {
        let rs_file_stem = Path::new(source_file)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown_file");

        let (date_str, time_str) = current_local_date_time();

        let dir_path = PathBuf::from("Results")
            .join("Testing")
            .join(rs_file_stem)
            .join(test_fn_name)
            .join(date_str);

        fs::create_dir_all(&dir_path).expect("Failed to create Results directory tree");
        dir_path.join(format!("{}.txt", time_str))
    }

    #[test]
    fn test_all_algorithms_on_all_cec2019_functions()
    {
        let test_fn_name  = get_fn_name(&test_all_algorithms_on_all_cec2019_functions);
        let log_file_path = prepare_log_file(file!(), test_fn_name);
        let mut log_buf   = String::new();

        let Np: usize        = 100;
        let max_iter: usize  = 1000;
        let max_evals: usize = max_iter * Np;

        let suite_start      = Instant::now();

        // Stores (func_num, func_name, optimum, Vec<(algo_name, best_score, elapsed)>)
        let mut all_suite_results: Vec<(usize, String, f64, Vec<(&'static str, f64, Duration)>)> =
            Vec::with_capacity(10);

        for func_num in 1..=10
        {
            let problem    = Cec2019::new(func_num);
            let func_start = Instant::now();

            // Spawn 6 threads in parallel for the current benchmark function
            let func_results: Vec<(&'static str, f64, Duration)> = thread::scope(|s|
            {
                // Thread 1: PSO
                let pso_handle = s.spawn(||
                {
                    let start       = Instant::now();
                    let custom_name = format!("PSO_CEC19_F{}", func_num);
                    let mut pso     = PSO::new
                    (
                        Np,
                        max_iter,
                        max_evals,
                        custom_name,
                        0.7298,
                        1.49618,
                        1.49618,
                        0.2,
                        BoundingStrategy::Clamping,
                        &problem,
                    );
                    pso.optimize(&problem);
                    ("PSO", pso.get_best_score(), start.elapsed())
                });

                // Thread 2: PSO_X
                let pso_x_handle = s.spawn(||
                {
                    let start        = Instant::now();
                    let custom_name  = format!("PSO_X_CEC19_F{}", func_num);
                    let hyper_params = PSO_X_HyperParameters::new
                    (
                        Topology_Module::Von_Neumann,
                        Model_Of_Influence::Best_Of_Neighborhood,
                        Inertia_Module::Adaptive_Velocity { w_max: 0.9, w_min: 0.4 },
                        Acceleration_Module::Time_Varying
                        {
                            c1_start : 2.5,
                            c1_end   : 0.5,
                            c2_start : 0.5,
                            c2_end   : 2.5,
                        },
                        DNPP_Module::Rectangular,
                        Random_Matrix_Module::Euclidean_Rotation,
                        Velocity_Clamping::Ratio(0.2),
                    );

                    let mut pso_x = PSO_X::new
                    (
                        Np,
                        max_iter,
                        max_evals,
                        custom_name,
                        hyper_params,
                        BoundingStrategy::Clamping,
                        &problem,
                    );
                    pso_x.optimize(&problem);
                    ("PSO_X", pso_x.get_best_score(), start.elapsed())
                });

                // Thread 3: SGO
                let sgo_handle = s.spawn(||
                {
                    let start       = Instant::now();
                    let custom_name = format!("SGO_CEC19_F{}", func_num);
                    let mut sgo     = SGO::new
                    (
                        Np,
                        max_iter,
                        max_evals,
                        custom_name,
                        0.2,
                        BoundingStrategy::Clamping,
                        &problem,
                    );
                    sgo.optimize(&problem);
                    ("SGO", sgo.get_best_score(), start.elapsed())
                });

                // Thread 4: DE
                let de_handle = s.spawn(||
                {
                    let start       = Instant::now();
                    let custom_name = format!("DE_CEC19_F{}", func_num);
                    let mut de      = DE::new
                    (
                        Np,
                        max_iter,
                        max_evals,
                        custom_name,
                        0.5,
                        0.9,
                        BoundingStrategy::Clamping,
                        &problem,
                    );
                    de.optimize(&problem);
                    ("DE", de.get_best_score(), start.elapsed())
                });

                // Thread 5: SHADE
                let shade_handle = s.spawn(||
                {
                    let start       = Instant::now();
                    let custom_name = format!("SHADE_CEC19_F{}", func_num);
                    let mut shade   = SHADE::new
                    (
                        Np,
                        max_iter,
                        max_evals,
                        custom_name,
                        100,
                        0.5,
                        0.9,
                        BoundingStrategy::Clamping,
                        &problem,
                    );
                    shade.optimize(&problem);
                    ("SHADE", shade.get_best_score(), start.elapsed())
                });

                // Thread 6: MPEDE
                let mpede_handle = s.spawn(||
                {
                    let start       = Instant::now();
                    let custom_name = format!("MPEDE_CEC19_F{}", func_num);
                    let mut mpede   = MPEDE::new
                    (
                        Np,
                        max_iter,
                        max_evals,
                        custom_name,
                        0.2,  // Indicator_Ratio
                        20,   // Reward_Interval
                        0.05, // P_Best_Ratio
                        0.1,  // Adaptation_Rate
                        1.0,  // Archive_Rate
                        BoundingStrategy::Clamping,
                        &problem,
                    );
                    mpede.optimize(&problem);
                    ("MPEDE", mpede.get_best_score(), start.elapsed())
                });

                vec!
                [
                    pso_handle.join().expect("PSO thread panicked"),
                    pso_x_handle.join().expect("PSO_X thread panicked"),
                    sgo_handle.join().expect("SGO thread panicked"),
                    de_handle.join().expect("DE thread panicked"),
                    shade_handle.join().expect("SHADE thread panicked"),
                    mpede_handle.join().expect("MPEDE thread panicked"),
                ]
            });

            tee!
            (
                log_buf,
                "\n--- CEC2019 F{}: {} (Optimum = {}, Wall Time = {:?}) ---",
                func_num,
                problem.name(),
                problem.optimal_value(),
                func_start.elapsed()
            );

            for &(algo_name, best_score, elapsed) in &func_results
            {
                tee!
                (
                    log_buf,
                    "  {:<6} | Best = {:>18.6} | Time = {:?}",
                    algo_name,
                    best_score,
                    elapsed
                );
            }

            // Flush progress after each function so partial results are saved if an assert trips
            fs::write(&log_file_path, &log_buf).expect("Failed to write log file");

            for &(algo_name, best_score, _elapsed) in &func_results
            {
                assert!
                (
                    best_score.is_finite(),
                    "F{} {} returned non-finite score",
                    func_num,
                    algo_name
                );
                assert!
                (
                    best_score >= problem.optimal_value() - 1e-9,
                    "F{} {} score {} went below theoretical optimum {}",
                    func_num,
                    algo_name,
                    best_score,
                    problem.optimal_value()
                );
            }

            all_suite_results.push((
                func_num,
                problem.name().to_string(),
                problem.optimal_value(),
                func_results,
            ));
        }

        // Print & log consolidated comparison table across all 10 functions
        tee!(log_buf, "\n==================== CEC 2019 FULL SUITE SUMMARY ====================");
        tee!
        (
            log_buf,
            "{:<5} | {:>14} | {:>14} | {:>14} | {:>14} | {:>14} | {:>14}",
            "Func", "PSO", "PSO_X", "SGO", "DE", "SHADE", "MPEDE"
        );
        tee!(log_buf, "{}", "-".repeat(103));

        for (func_num, _name, _opt, results) in &all_suite_results
        {
            tee!
            (
                log_buf,
                "F{:<4} | {:>14.4} | {:>14.4} | {:>14.4} | {:>14.4} | {:>14.4} | {:>14.4}",
                func_num,
                results[0].1, // PSO
                results[1].1, // PSO_X
                results[2].1, // SGO
                results[3].1, // DE
                results[4].1, // SHADE
                results[5].1, // MPEDE
            );
        }

        tee!(log_buf, "Total suite wall time: {:?}", suite_start.elapsed());
        println!("\nResults logged to: {}", log_file_path.display());

        fs::write(&log_file_path, &log_buf).expect("Failed to write final log file");
    }
}