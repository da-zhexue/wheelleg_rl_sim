# SW2URDF Export Report

Status: WARN
Generated: 2026-11-27 14:54:51 +08:00
Plugin version: 1.6
Commit version: 49c01cb8c9ad
Commit hash: 49c01cb8c9ad
Build version: 1.6.0.0
Build time UTC: 2026-09-08T05:35:56Z
Dirty state: false
Robot name: robot
ROS package: wheelleg_urdf
Selected targets: MuJoCo MJCF
Unselected target directories: retained and not validated by this export
Export meshes: true
Mesh format: STL
Export parameters: export_meshes=true, mesh_format=STL, inertial_validation_rows=231, mesh_manifest_rows=0, requested_collision_strategies=none, effective_collision_strategies=none, collision_urdf_refs=none, stl_reduction_ratios=none, stl_quality_settings=none
Elapsed: 00:07

## Health Summary

| Check | Status | Detail |
| --- | --- | --- |
| Overall | WARN | failures=0, warnings=1 |
| ROS package completeness | SKIP | critical_missing=0, optional_missing=0 |
| ROS package parity | SKIP | critical_mismatches=0, optional_mismatches=0 |
| Inertial validation | PASS | rows=231, failures=0, warnings=0 |
| Mesh manifest paths | WARN | rows=0, missing_visual=0, missing_collision=0 |
| Collision strategy | PASS | fallbacks=0, requested=none, effective=none, urdf_refs=none |
| STL reduction | WARN | stats_rows=0, high_estimate_errors=0, ratios=none |

## Export Parameters

| Parameter | Value |
| --- | --- |
| output_root | E:\Download\rl\wheelleg_ds\urdf\ |
| robot_name | robot |
| ros1_package_name | wheelleg_urdf |
| ros2_package_name | wheelleg_urdf |
| ros1_package_directory | E:\Download\rl\wheelleg_ds\urdf\ROS1\wheelleg_urdf\ |
| ros2_package_directory | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\ |
| ros1_urdf | E:\Download\rl\wheelleg_ds\urdf\ROS1\wheelleg_urdf\urdf\robot.urdf |
| ros2_urdf | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\urdf\robot.urdf |
| export_meshes | true |
| mesh_format | STL |
| inertial_validation_rows | 231 |
| mesh_manifest_rows | 0 |
| requested_collision_strategies | none |
| effective_collision_strategies | none |
| collision_urdf_refs | none |
| stl_reduction_ratios | none |
| stl_quality_settings | none |

## Package Files

| Item | Status | Required | Path |
| --- | --- | --- | --- |

## ROS Package Parity

- Parity rows: 0
- Parity mismatches: 0

| Category | Relative path | ROS 1 | ROS 2 | Required |
| --- | --- | --- | --- | --- |

## Inertial Validation

- Inertial validation rows: 231
- Failed rows: 0
- Warning rows: 0
- Physical inertia failures: 0
- Magnitude warnings: 0
- Inertia display warnings: 0
- Display blocked by invalid physics: 0
- Display failed after valid physics: 0
- Failed links: none
- Warning links: none
- Magnitude warning links: none
- Display failure links: none
- CSV: config/inertial_validation.csv

### Inertial Link Summary

| Link | Coordinate system | Status | Rows | Numeric | Physical failures | Magnitude warnings | Display warnings | Max abs error | Max relative error | Failed quantities | Warning quantities |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base_link | 坐标系1 - 底盘_RS02版_四座一致-1 | PASS | 21 | 10 | 0 | 0 | 0 | 1.38777878078145E-17 | 0.01% | none | none |
| calf_link_1 | 坐标系1 - 连杆1-2 | PASS | 21 | 10 | 0 | 0 | 0 | 2.22044604925031E-16 | 0% | none | none |
| calf_link_2 | 坐标系1 - 连杆2-2 | PASS | 21 | 10 | 0 | 0 | 0 | 3.33066907387547E-16 | 0% | none | none |
| calf_link_3 | 坐标系1 - 连杆1-1 | PASS | 21 | 10 | 0 | 0 | 0 | 1.11022302462516E-16 | 0% | none | none |
| calf_link_4 | 坐标系1 - 连杆2-1 | PASS | 21 | 10 | 0 | 0 | 0 | 1.11022302462516E-16 | 0% | none | none |
| thigh_link_1 | 坐标系1 - 连杆3-RS02-1 | PASS | 21 | 10 | 0 | 0 | 0 | 1.6940658945086E-21 | 0% | none | none |
| thigh_link_2 | 坐标系1 - 连杆3-RS02-3 | PASS | 21 | 10 | 0 | 0 | 0 | 3.46944695195361E-18 | 0.03% | none | none |
| thigh_link_3 | 坐标系1 - 连杆3-RS02-2 | PASS | 21 | 10 | 0 | 0 | 0 | 1.6940658945086E-21 | 0% | none | none |
| thigh_link_4 | 坐标系1 - 连杆3-RS02-4 | PASS | 21 | 10 | 0 | 0 | 0 | 1.6940658945086E-21 | 3.36% | none | none |
| wheel_link_1 | 坐标系1 - N5065电机_改-2 | PASS | 21 | 10 | 0 | 0 | 0 | 1.11022302462516E-16 | 0% | none | none |
| wheel_link_2 | 坐标系1 - N5065电机_改-1 | PASS | 21 | 10 | 0 | 0 | 0 | 2.71050543121376E-20 | 0% | none | none |

## Mesh Manifest

- Mesh manifest rows: 0
- Visual meshes present: 0/0
- Collision meshes present: 0/0
- Visual mesh bytes: 0
- Collision mesh bytes: 0
- Visual STL triangles: 0
- Collision STL triangles: 0
- Average collision mesh byte reduction vs visual: none
- Average collision mesh triangle reduction vs visual: none
- Baseline estimated visual STL bytes: 0
- Baseline estimated visual STL triangles: 0
- Estimated visual STL bytes: 0
- Estimated visual STL triangles: 0
- Requested STL reduction ratios: none
- STL quality settings: none
- Average estimated STL reduction: none
- Average actual STL reduction: none
- Requested collision strategies: none
- Effective collision strategies: none
- Collision URDF refs: none
- Collision strategy fallbacks: 0
- CSV: config/mesh_manifest.csv

## STL Reduction Details

| Link | Quality | Ratio | Custom | Deviation (m) | Angle tolerance (rad) | Baseline est. bytes | Baseline est. triangles | Estimated bytes | Estimated triangles | Actual visual bytes | Actual visual triangles | Estimate error | Estimated reduction | Actual reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none |  |  |  |  |  |  |  |  |  |  |  | none | none | none |

## Collision Strategies

| Link | Requested | Effective | Geometry | URDF collision ref | Notes | Collision artifact exists | Collision artifact bytes | Collision artifact triangles | Byte reduction vs visual | Triangle reduction vs visual | Collision artifact URI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | none | none | none | none | none | false |  |  | none | none |  |

## Findings

- WARN: No mesh manifest rows were produced.


Native geometry and relative asset references were validated by this target's exporter. See export_report.json for its format-specific validation results.
