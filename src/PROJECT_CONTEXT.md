# PROJECT CONTEXT – DO NOT CHANGE CORE LOGIC

This project implements a Track A reasoning system for the
Kharagpur Data Science Hackathon.

Core goal:
- Given a long narrative (novels)
- And a hypothetical backstory (CSV claim)
- Decide whether the backstory is CONSISTENT, CONTRADICTORY, or NEUTRAL
  with respect to the novel.

IMPORTANT CONSTRAINTS:
- Do NOT rename existing functions
- Do NOT refactor processing.py or main.py unless explicitly asked
- Do NOT introduce new models unless requested
- Keep the NLI-based reasoning pipeline intact
- Only extend logic, do not rewrite it

CURRENT STATUS:
- processing.py loads hypotheses, chunks novels, retrieves evidence,
  applies NLI, aggregates results
- main.py orchestrates full end-to-end inference
- Step 1.9 is complete and producing structured CSV output

NEXT GOAL (Step 2.0):
- Improve reasoning quality via calibration and evaluation
- Integrate train.csv WITHOUT changing core logic
- Prepare system for final submission

Any changes must be minimal, additive, and reversible.
