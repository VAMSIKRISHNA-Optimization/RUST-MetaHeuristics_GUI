#[cfg(test)]
mod tests 
{
    use ndarray::{Array1, Array2};

    use crate::algorithm_structure::{ BoundingStrategy, FitnessEvaluation, Optimize,};
    use crate::algorithms::pso_variants::PSO_Basic::PSO;
    use crate::algorithms::sgo_variants::SGO_Basic::SGO;
    use crate::benchmarks::CEC2019::Cec2019;
    use crate::core::problem::Problem;

    #[test]
    fn test_cec2019_all_functions_smoke() 
    {
        for func_num in 1..=10 
        {
            let problem     = Cec2019::new(func_num);
            let test_point = vec![0.5; problem.dimensions()];
            let fitness         = problem.evaluate(&test_point);

            println!("F{} ({}) -> f(0.5) = {}", func_num, problem.name(), fitness);

            assert!
            (
                fitness.is_finite(),
                "F{} returned non-finite fitness: {}",
                func_num,
                fitness
            );
            assert!
            (
                fitness >= problem.optimal_value() - 1e-9,
                "F{} returned fitness {} below theoretical optimum {}",
                func_num,
                fitness,
                problem.optimal_value()
            );
        }
    }

    #[test]
    fn test_cec2019_batch_matches_single() 
    {
        let problem = Cec2019::new(4); // 10D Shifted Rotated Rastrigin
        let dim       = problem.dimensions();
        let pop_size  = 5;

        let mut pop = Array2::<f64>::zeros((pop_size, dim));
        for i in 0..pop_size 
        {
            for d in 0..dim 
            {
                pop[[i, d]] = (i as f64 - 2.0) * 10.0 + d as f64;
            }
        }

        let mut batch_fitness = Array1::<f64>::zeros(pop_size);
        problem.evaluate_batch(&pop, &mut batch_fitness);

        for i in 0..pop_size 
        {
            let single = problem.evaluate(pop.row(i).as_slice().unwrap());
            assert!
            (
                (batch_fitness[i] - single).abs() < 1e-12,
                "Batch vs single mismatch at row {}: {} vs {}",
                i,
                batch_fitness[i],
                single
            );
        }
    }

    #[test]
    fn test_sgo_on_cec2019_f4() 
    {
        let problem = Cec2019::new(4);

        let mut sgo = SGO::new
        (
            40,
            200,
            8000,
            "SGO_CEC19_F4",
            0.2,
            BoundingStrategy::Clamping,
            &problem,
        );

        sgo.optimize(&problem);
        let best = sgo.get_best_score();
        println!("SGO best score on F4: {}", best);

        assert!(best.is_finite());
        assert!(best >= problem.optimal_value() - 1e-9);
    }

    #[test]
    fn testing_SGO_on_all_CEC2019_functions() 
    {
        for func_num in 1..=10 
        {
            let problem = Cec2019::new(func_num);
            let custom_name = format!("SGO_CEC19_{}", func_num); // Store the String first

            let Np = 100; // Number of particles
            let max_iter = 1000; // Maximum number of iterations
            let max_evals = max_iter * Np; // Maximum number of fitness evaluations


            let mut sgo = SGO::new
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
            let best = sgo.get_best_score();
            println!("SGO best score on F{}: {}", func_num, best);

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }

    #[test]
    fn test_pso_on_cec2019_f4() 
    {
        let problem = Cec2019::new(4);

        let mut pso = PSO::new
        (
            40,
            200,
            8000,
            "PSO_CEC19_F4",
            0.7298,
            1.49618,
            1.49618,
            0.2,
            BoundingStrategy::Clamping,
            &problem,
        );

        pso.optimize(&problem);
        let best = pso.get_best_score();
        println!("PSO best score on F4: {}", best);

        assert!(best.is_finite());
        assert!(best >= problem.optimal_value() - 1e-9);
    }

    #[test]
    fn testing_PSO_on_all_CEC2019_functions() 
    {
        for func_num in 1..=10 
        {
            let problem = Cec2019::new(func_num);
            let custom_name = format!("PSO_CEC19_{}", func_num); // Store the String first

            let Np = 100; // Number of particles
            let max_iter = 2000; // Maximum number of iterations
            let max_evals = max_iter * Np; // Maximum number of fitness evaluations

            let mut pso = PSO::new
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
            let best = pso.get_best_score();
            println!("PSO best score on F{}: {}", func_num, best);

            assert!(best.is_finite());
            assert!(best >= problem.optimal_value() - 1e-9);
        }
    }
}