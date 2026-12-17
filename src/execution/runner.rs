// Background thread coordinator (thread::scope + mpsc + AtomicBool)
use crate::execution::types::{AlgorithmKind, RunConfig, RunMessage};
use rand::Rng;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

pub fn spawn_mock_run(config: RunConfig, cancel: Arc<AtomicBool>) -> Receiver<RunMessage>
{
    let (tx, rx) = mpsc::channel();

    thread::spawn(move ||
    {
        for &func_num in &config.functions
        {
            if cancel.load(Ordering::Relaxed)
            {
                let _ = tx.send(RunMessage::Cancelled);
                return;
            }

            let optimum = config.suite.optimal_value(func_num);
            let dim     = config.suite.fixed_dimension_for(func_num).unwrap_or(config.dim);
            let _ = tx.send(RunMessage::Started
            {
                func_num,
                func_name: config.suite.function_label(func_num),
                optimum,
                dim,
            });

            thread::scope(|s|
            {
                for &algo in &config.algorithms
                {
                    let tx_worker     = tx.clone();
                    let cancel_worker = Arc::clone(&cancel);
                    let max_iter      = config.max_iter.max(1);

                    s.spawn(move ||
                    {
                        let start = Instant::now();
                        let mut rng = rand::thread_rng();
                        let pop_size  = config.pop_size.max(1);
                        let max_evals = pop_size * max_iter;

                        // Give each algorithm a slightly different convergence speed
                        let speed = match algo
                        {
                            AlgorithmKind::SHADE => 0.022,
                            AlgorithmKind::MPEDE => 0.019,
                            AlgorithmKind::DE    => 0.014,
                            AlgorithmKind::PSO_X => 0.012,
                            AlgorithmKind::SGO   => 0.011,
                            AlgorithmKind::PSO   => 0.008,
                        };

                        let mut error = (10.0_f64).powf(2.0 + (func_num as f64 % 3.0));
                        let floor     = (10.0_f64).powf(-8.0 + (func_num as f64 % 4.0) * 0.8);
                        let mut best  = optimum + error;
                        let step_chunk = (max_iter / 60).max(1);

                        for iter in 0..max_iter
                        {
                            if cancel_worker.load(Ordering::Relaxed)
                            {
                                return;
                            }

                            let drop_factor = if rng.gen_range(0.0_f64..1.0) < 0.35
                            {
                                1.0 - speed * rng.gen_range(0.5_f64..2.5)
                            }
                            else
                            {
                                1.0
                            };

                            error = (error * drop_factor.max(0.2)).max(floor);
                            best  = optimum + error;

                            if iter % step_chunk == 0 || iter + 1 == max_iter
                            {
                                let evals = ((iter + 1) * pop_size).min(max_evals);
                                let _ = tx_worker.send(RunMessage::Progress
                                {
                                    func_num,
                                    algo,
                                    evals,
                                    best_score: best,
                                });
                                thread::sleep(Duration::from_millis(18));
                            }
                        }

                        let _ = tx_worker.send(RunMessage::AlgoFinished
                        {
                            func_num,
                            algo,
                            best_score: best,
                            elapsed: start.elapsed(),
                        });
                    });
                }
            });
        }

        if cancel.load(Ordering::Relaxed)
        {
            let _ = tx.send(RunMessage::Cancelled);
        }
        else
        {
            let _ = tx.send(RunMessage::AllFinished);
        }
    });

    rx
}