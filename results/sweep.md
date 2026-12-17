| dataset | robot_type | registry | fps | state/action | units | lag ms | high | med | sample |
|---|---|---|---|---|---|---|---|---|---|
| lerobot/svla_so100_pickplace | so100 | so100 | 30 | 6/6 | deg | 100 | 0 | 0 | 50 eps |
| lerobot/svla_so100_stacking | so100 | so100 | 30 | 6/6 | deg | 100 | 0 | 1 | 56 eps |
| VoicAndrei/so100_kitchen | so100 | so100 | 30 | 6/6 | deg | 100 | 0 | 0 | 78 eps |
| 00ri/so100_battery | so100 | so100 | 30 | 6/6 | deg | 100 | 0 | 0 | 41 eps |
| lerobot/svla_so101_pickplace | so100_follower | so100 | 30 | 6/6 | deg | 133 | 0 | 0 | 50 eps |
| lerobot/so101_sim_blue_cube | so_follower | so101 | 30 | 6/6 | deg | 33 | 0 | 0 | 60 eps |
| StrandsAgents/so101_arm2_fill_wrist | so_follower | so101 | 30 | 6/6 | deg | 100 | 0 | 0 | 65 eps |
| lerobot/koch_pick_place_5_lego | unknown | - | 30 | 6/6 | - | 100 | 0 | 1 | 50 eps |
| aliberts/koch_tutorial | koch | koch | 30 | 6/6 | deg | 67 | 0 | 0 | 47 eps |
| lerobot/aloha_sim_transfer_cube_human | aloha | aloha | 50 | 14/14 | rad | 40 | 0 | 0 | 50 eps |
| lerobot/aloha_sim_insertion_scripted | aloha | aloha | 50 | 14/14 | rad | 20 | 0 | 0 | 50 eps |
| physical-intelligence/libero | panda | franka_panda | 10 | None/None | - | - | 0 | 1 | 72 eps |
| lerobot/libero | panda | franka_panda | 10 | 8/7 | - | - | 2 | 0 | 73 eps |
| HuggingFaceVLA/libero | panda | franka_panda | 10 | 8/7 | - | - | 2 | 0 | 73 eps |
| IPEC-COMMUNITY/libero_90_no_noops_lerobot | franka | franka_panda | 20 | 8/7 | - | - | 0 | 0 | 142 eps |
| lerobot/droid_1.0.1 | Franka | franka_panda | 15 | 8/8 | rad | 200 | 0 | 1 | 1074 eps |
| IPEC-COMMUNITY/bridge_orig_lerobot | widowx | widowx | 5 | 8/7 | - | - | 0 | 0 | 554 eps |
| jesbu1/bridge_v2_lerobot | widowx | widowx | 5 | 7/7 | - | - | 0 | 0 | 527 eps |
| lerobot/metaworld_mt50 | metaworld | sawyer_metaworld | 80 | 4/4 | - | - | 0 | 1 | 178 eps |
| lerobot/xarm_lift_medium | unknown | - | 15 | 4/4 | - | - | 0 | 1 | 800 eps |

## Across datasets of the same robot

- franka_panda: 5 datasets disagree on fps: 10.0, 15.0, 20.0
- franka_panda: 5 datasets disagree on action_dim: 7, 8
- franka_panda: 5 datasets disagree on robot_type: Franka, franka, panda
- so100: 5 datasets disagree on robot_type: so100, so100_follower
- so101: action-to-state lag ranges 33-100 ms across datasets

## Findings

- **lerobot/svla_so100_stacking** [medium] `episode.dead` 5 episode(s) with no action change
- **lerobot/koch_pick_place_5_lego** [medium] `robot_type.unknown` robot_type 'unknown' is not in the registry
- **physical-intelligence/libero** [medium] `features.nonstandard` no observation.state or action; vector features are ['actions', 'state'], so most checks did not run
- **lerobot/libero** [high] `names.count` observation.state names 1 channels, data has 8
- **lerobot/libero** [high] `names.count` action names 1 channels, data has 7
- **HuggingFaceVLA/libero** [high] `names.count` observation.state names 1 channels, data has 8
- **HuggingFaceVLA/libero** [high] `names.count` action names 1 channels, data has 7
- **lerobot/droid_1.0.1** [medium] `episode.dead` 6 episode(s) with no action change
- **lerobot/metaworld_mt50** [medium] `names.missing` observation.state has 4 channels and no names
- **lerobot/xarm_lift_medium** [medium] `robot_type.unknown` robot_type 'unknown' is not in the registry
