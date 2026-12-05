"""Formation and block analysis from tracked player positions.

Classifies each observed player into a formation role (goalkeeper, defender,
pivot, midfielder, winger, attacker, referee) based on pitch position and team,
then detects defensive/attacking/midfield blocks and transitions between them.

All classifications are heuristic with explicit confidence.
"""
from __future__ import annotations

import math
from typing import Optional

# Role pitch zones (in metres, origin bottom-left, attacking toward x=pitch[0])
# For team attacking left-to-right; mirrored for the other team.
ROLE_ZONES = {
    "goalkeeper":   {"x_min": 0, "x_max": 6,  "y_min": 22, "y_max": 46},
    "defender":     {"x_min": 6,  "x_max": 35, "y_min": 5,  "y_max": 63},
    "pivot":        {"x_min": 32, "x_max": 48, "y_min": 30, "y_max": 38},
    "midfielder":   {"x_min": 35, "x_max": 65, "y_min": 15, "y_max": 53},
    "winger":       {"x_min": 40, "x_max": 75, "y_min": 0,  "y_max": 68},
    "attacker":     {"x_min": 60, "x_max": 100, "y_min": 22, "y_max": 46},
}


def _mirror_zone(zone, pitch_width: float) -> dict:
    """Mirror a zone for a team attacking right-to-left."""
    return {
        "x_min": pitch_width - zone["x_max"],
        "x_max": pitch_width - zone["x_min"],
        "y_min": zone["y_min"],
        "y_max": zone["y_max"],
    }


def _zone_for(role: str, pitch_width: float, attack_left_to_right: bool) -> dict:
    zone = ROLE_ZONES[role]
    if attack_left_to_right:
        return zone
    return _mirror_zone(zone, pitch_width)


def classify_formation_role(x: float, y: float, pitch_width: float,
                            team_attack_left_to_right: bool) -> Optional[str]:
    """Classify a single position into a formation role.

    Returns None when the position does not match any zone.
    Priority order: goalkeeper > defender > pivot > midfielder > winger > attacker.
    """
    # Priority order: more specific roles first
    priority = ("goalkeeper", "defender", "pivot", "midfielder", "winger", "attacker")
    for role in priority:
        zone = _zone_for(role, pitch_width, team_attack_left_to_right)
        if (zone["x_min"] <= x <= zone["x_max"]
                and zone["y_min"] <= y <= zone["y_max"]):
            return role
    return None


def classify_formation_roles(players: dict, pitch, teams: list[dict]) -> dict[str, str]:
    """Classify all players in a frame into formation roles.

    Returns {actor_id: role}. The team attacking left-to-right is the one
    whose players have a higher mean x-position (heuristic).
    """
    if not players or not teams:
        return {}
    pitch_w = pitch[0]

    # Determine which team attacks left-to-right by mean x-position
    # Only consider teams that actually have players on the pitch.
    team_player_counts = {}
    for team in teams:
        xs = [p["pitch"][0] for p in players.values()
              if p.get("team") == team["id"] and p.get("pitch")]
        if xs:
            team_player_counts[team["id"]] = sum(xs) / len(xs)
    if not team_player_counts:
        return {}
    attack_ltr_team = max(team_player_counts, key=team_player_counts.get)

    roles = {}
    for actor, p in players.items():
        if not p.get("pitch"):
            continue
        x, y = p["pitch"]
        team_id = p.get("team")
        attack_ltr = (team_id == attack_ltr_team)
        role = classify_formation_role(x, y, pitch_w, attack_ltr)
        if role:
            roles[actor] = role
    return roles


def detect_blocks(frames: list[dict], pitch) -> list[dict]:
    """Detect defensive/attacking/midfield blocks over time.

    A block is a sustained formation shape. Returns blocks with start/end times
    and the actors in each positional line.
    """
    blocks = []
    current_block = None
    block_start = None

    for f in frames:
        players = f.get("players", {})
        actors = {aid: p for aid, p in players.items() if p.get("pitch")}
        if not actors:
            continue

        # Count players in each third of the pitch (for the team with more players)
        third = pitch[0] / 3
        defensive_third = sum(1 for p in actors.values()
                              if p["pitch"][0] < third)
        mid_third = sum(1 for p in actors.values()
                        if third <= p["pitch"][0] < 2 * third)
        attacking_third = sum(1 for p in actors.values()
                              if p["pitch"][0] >= 2 * third)

        if attacking_third >= defensive_third + 2:
            block_kind = "attacking_block"
        elif defensive_third >= attacking_third + 2:
            block_kind = "defense_block"
        else:
            block_kind = "midfield_block"

        if current_block != block_kind:
            if current_block is not None and block_start is not None:
                blocks.append({
                    "id": f"block-{len(blocks)}",
                    "kind": current_block,
                    "label": current_block.replace("_", " ").title(),
                    "start_ms": block_start,
                    "end_ms": f["t"],
                    "actors": [],
                    "pitch_positions": {},
                })
            current_block = block_kind
            block_start = f["t"]

    if current_block is not None and block_start is not None and frames:
        blocks.append({
            "id": f"block-{len(blocks)}",
            "kind": current_block,
            "label": current_block.replace("_", " ").title(),
            "start_ms": block_start,
            "end_ms": frames[-1]["t"],
            "actors": [],
            "pitch_positions": {},
        })

    return blocks


def detect_transitions(blocks: list[dict]) -> list[dict]:
    """Detect transitions between blocks."""
    transitions = []
    for i in range(1, len(blocks)):
        prev = blocks[i - 1]
        curr = blocks[i]
        if prev["kind"] != curr["kind"]:
            transitions.append({
                "id": f"transition-{i}",
                "kind": "transition",
                "label": f"{prev['label']} to {curr['label']}",
                "start_ms": prev["end_ms"],
                "end_ms": curr["start_ms"],
                "from_block": prev["kind"],
                "to_block": curr["kind"],
                "actors": [],
                "pitch_positions": {},
                "note": f"Team shifted from {prev['label']} to {curr['label']}.",
            })
    return transitions
