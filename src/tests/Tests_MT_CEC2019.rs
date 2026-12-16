#[cfg(test)]
mod tests
{
    use std::thread;
    use std::time::{Duration, Instant};

    use crate::algorithm_structure::{BoundingStrategy, FitnessEvaluation, Optimize};
    use crate::algorithms::de_variants::{DE_Basic::DE, MPEDE::MPEDE, SHADE::SHADE};
    use crate::algorithms::pso_variants::PSO_Basic::PSO;
    use crate::algorithms::sgo_variants::SGO_Basic::SGO;
    use crate::benchmarks::CEC2019::Cec2019;
    use crate::core::problem::Problem;

    #[test]
    fn test_parallel_algorithms_on_cec2019_f4()
    {
        // Shared benchmark problem created once on the main thread
        let problem = Cec2019::new(4); // 10D Shifted Rotated Rastrigin
        let Np        = 100;
        let max_iter  = 1000;
        let max_evals = max_iter * Np;

        // Run all 5 algorithms concurrently on separate OS threads
        let results: Vec<(&str, f64, Duration)> = thread::scope(|s|
        {
            // Thread 1: PSO
            let pso_handle = s.spawn(||
            {
                let start   = Instant::now();
                let mut pso = PSO::new
                (
                    Np,
                    max_iter,
                    max_evals,
                    "PSO_CEC19_F4",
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

            // Thread 2: SGO
            let sgo_handle = s.spawn(||
            {
                let start   = Instant::now();
                let mut sgo = SGO::new
                (
                    Np,
                    max_iter,
                    max_evals,
                    "SGO_CEC19_F4",
                    0.2,
                    BoundingStrategy::Clamping,
                    &problem,
                );
                sgo.optimize(&problem);
                ("SGO", sgo.get_best_score(), start.elapsed())
            });

            // Thread 3: DE
            let de_handle = s.spawn(||
            {
                let start  = Instant::now();
                let mut de = DE::new
                (
                    Np,
                    max_iter,
                    max_evals,
                    "DE_CEC19_F4",
                    0.5, // Scaling factor F
                    0.9, // Crossover probability CR
                    BoundingStrategy::Clamping,
                    &problem,
                );
                de.optimize(&problem);
                ("DE", de.get_best_score(), start.elapsed())
            });

            // Thread 4: SHADE
            let shade_handle = s.spawn(||
            {
                let start     = Instant::now();
                let mut shade = SHADE::new
                (
                    Np,
                    max_iter,
                    max_evals,
                    "SHADE_CEC19_F4",
                    100, // Memory size
                    0.5,
                    0.9,
                    BoundingStrategy::Clamping,
                    &problem,
                );
                shade.optimize(&problem);
                ("SHADE", shade.get_best_score(), start.elapsed())
            });

            // Thread 5: MPEDE
            let mpede_handle = s.spawn(||
            {
                let start     = Instant::now();
                let mut mpede = MPEDE::new
                (
                    Np,
                    max_iter,
                    max_evals,
                    "MPEDE_CEC19_F4",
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

            // Wait for all 5 threads to finish and collect their results
            vec!
            [
                pso_handle.join().expect("PSO thread panicked"),
                sgo_handle.join().expect("SGO thread panicked"),
                de_handle.join().expect("DE thread panicked"),
                shade_handle.join().expect("SHADE thread panicked"),
                mpede_handle.join().expect("MPEDE thread panicked"),
            ]
        });

        println!
        (
            "\n=== Parallel Results on CEC2019 {} (Optimum = {}) ===",
            problem.name(),
            problem.optimal_value()
        );

        for (algo_name, best_score, elapsed) in results
        {
            println!
            (
                "{:<8} | Best Score = {:>16.6} | Time = {:?}",
                algo_name, best_score, elapsed
            );

            assert!(best_score.is_finite(), "{} returned non-finite score", algo_name);
            assert!
            (
                best_score >= problem.optimal_value() - 1e-9,
                "{} returned score {} below theoretical optimum {}",
                algo_name,
                best_score,
                problem.optimal_value()
            );
        }
    }
}