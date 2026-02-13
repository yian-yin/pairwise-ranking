"""Simulate soccer outcomes using the fitted depth/luck parameters.

For each simulation:
  1. Draw N(0,1) skill scores for every team
  2. Walk the original match schedule (same pairs)
  3. For each match, compute P(team_a beats team_b) via the score function
  4. Draw a uniform random number to decide the winner
  5. Write the result as a GML file
"""

import os
import numpy as np
import networkx as nx
import ranking
from ranking.util import score_function, get_string_indices_dict

# Fitted parameters from depth_and_luck model on soccer.gml
ALPHA = 0.039  # luck
BETA = 1.838   # depth
N_SIMS = 100
SEED = 42

INPUT_FILE = "data/gml_files/soccer.gml"
OUTPUT_DIR = "data/simulations/soccer"


def load_schedule(path):
    """Load match schedule and return (teams, matches).

    matches is a list of (team_a, team_b) preserving the original schedule
    (team_a = original winner, team_b = original loser, but we ignore that).
    """
    match_list = ranking.read_match_list(path)
    teams = list(get_string_indices_dict(match_list).keys())
    schedule = [(m["winner"], m["loser"]) for m in match_list]
    return teams, schedule


def simulate_once(teams, schedule, alpha, beta, rng):
    """Generate random scores and simulate all matches."""
    scores = {team: rng.standard_normal() for team in teams}

    results = []
    for team_a, team_b in schedule:
        s_diff = scores[team_a] - scores[team_b]
        p_a_wins = score_function(s_diff, alpha=alpha, beta=beta)
        if rng.random() < p_a_wins:
            results.append((team_a, team_b))  # team_a wins
        else:
            results.append((team_b, team_a))  # team_b wins
    return scores, results


def write_gml(path, teams, results):
    """Write simulation results as a GML file using networkx for proper encoding."""
    G = nx.MultiDiGraph()
    for team in teams:
        G.add_node(team)
    for winner, loser in results:
        G.add_edge(winner, loser)
    nx.write_gml(G, path)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    teams, schedule = load_schedule(INPUT_FILE)
    print(f"Loaded schedule: {len(teams)} teams, {len(schedule)} matches")
    print(f"Parameters: alpha={ALPHA}, beta={BETA}")

    rng = np.random.default_rng(SEED)

    for i in range(N_SIMS):
        scores, results = simulate_once(teams, schedule, ALPHA, BETA, rng)
        out_path = os.path.join(OUTPUT_DIR, f"sim_{i:03d}.gml")
        write_gml(out_path, teams, results)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{N_SIMS} simulations done")

    print(f"All {N_SIMS} simulations saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
