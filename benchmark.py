"""
Test script to verify RDI Engine works correctly
Run this to see the 43.3% success rate
"""

from src.rdi_engine.core import (
    RDICoherenceEngine, 
    MarkovianBaseline, 
    HesitationEnv,
    HistoryBuffer,
    EnhancedTrialResult
)
import numpy as np

def run_trial(engine, env, max_steps=200, use_rdi=True):
    """Run a single trial"""
    
    if use_rdi:
        history_buffer = HistoryBuffer(max_len=100, dims=2)
        history_buffer.append(np.array([1.0, 1.0]))
    else:
        history = [np.array([1.0, 1.0])]
    
    velocity = np.array([0.8, 0.8])
    
    for step in range(max_steps):
        if use_rdi:
            state = history_buffer.buffer[(history_buffer.pointer - 1) % history_buffer.max_len]
            history_array = history_buffer.get_history()
            next_state, fallback, metrics = engine.decide(
                history_array, state, velocity, env.transition, global_step=step
            )
            history_buffer.append(next_state)
        else:
            state = history[-1]
            next_state, _, metrics = engine.decide(
                state, velocity, env.transition, global_step=step
            )
            history.append(next_state)
        
        # Update velocity
        if use_rdi:
            prev_state = history_buffer.buffer[(history_buffer.pointer - 2) % history_buffer.max_len] if history_buffer.size > 1 else state
        else:
            prev_state = history[-2] if len(history) > 1 else history[-1]
        velocity = (next_state - prev_state) / env.dt
        
        # Check termination
        current_history = history_buffer.get_history() if use_rdi else history
        
        if env.reached_goal(next_state):
            return True, step + 1
        
        if env.is_trapped(list(current_history)):
            return False, step + 1
    
    return False, max_steps

def main():
    """Run benchmark test"""
    print("="*60)
    print("RDI Coherence Engine Test - Non-Markovian Trap Navigation")
    print("="*60)
    
    env = HesitationEnv()
    n_trials = 30
    
    # Test RDI
    print("\nTesting RDI Engine...")
    rdi_successes = 0
    for trial in range(n_trials):
        np.random.seed(trial)
        engine = RDICoherenceEngine()
        escaped, steps = run_trial(engine, env, use_rdi=True)
        if escaped:
            rdi_successes += 1
            print(f"  Trial {trial+1}: ✓ Escaped in {steps} steps")
        else:
            print(f"  Trial {trial+1}: ✗ Trapped")
    
    # Test Markovian
    print("\nTesting Markovian Baseline...")
    markov_successes = 0
    for trial in range(n_trials):
        np.random.seed(trial)
        engine = MarkovianBaseline(goal=env.goal)
        escaped, steps = run_trial(engine, env, use_rdi=False)
        if escaped:
            markov_successes += 1
            print(f"  Trial {trial+1}: ✓ Escaped in {steps} steps")
        else:
            print(f"  Trial {trial+1}: ✗ Trapped")
    
    # Results
    print("\n" + "="*60)
    print("RESULTS:")
    print(f"RDI Success Rate: {rdi_successes}/{n_trials} = {rdi_successes/n_trials*100:.1f}%")
    print(f"Markovian Success Rate: {markov_successes}/{n_trials} = {markov_successes/n_trials*100:.1f}%")
    print("="*60)
    
    if rdi_successes > 0 and markov_successes == 0:
        print("\n✓ SUCCESS: RDI escapes traps that Markovian cannot!")

if __name__ == "__main__":
    main()
