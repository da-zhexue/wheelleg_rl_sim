# SW2URDF Export Report

Status: PASS
Generated: 2026-11-27 14:54:50 +08:00
Plugin version: 1.6
Commit version: 49c01cb8c9ad
Commit hash: 49c01cb8c9ad
Build version: 1.6.0.0
Build time UTC: 2026-09-08T05:35:56Z
Dirty state: false
Robot name: robot
ROS package: wheelleg_urdf
Selected targets: ROS 2
Unselected target directories: retained and not validated by this export
Export meshes: true
Mesh format: STL
Export parameters: export_meshes=true, mesh_format=STL, inertial_validation_rows=231, mesh_manifest_rows=11, requested_collision_strategies=VisualMesh=11, effective_collision_strategies=VisualMesh=11, collision_urdf_refs=mesh=11, stl_reduction_ratios=0=11, stl_quality_settings=coarse=11
Elapsed: 00:06

## Health Summary

| Check | Status | Detail |
| --- | --- | --- |
| Overall | PASS | failures=0, warnings=0 |
| ROS 2 URDF | PASS | links=11, joints=10, mesh_refs=22, missing_mesh_refs=0, duplicate_links=0, duplicate_joints=0 |
| ROS package completeness | PASS | critical_missing=0, optional_missing=0 |
| ROS package parity | SKIP | critical_mismatches=0, optional_mismatches=0 |
| Inertial validation | PASS | rows=231, failures=0, warnings=0 |
| Mesh manifest paths | PASS | rows=11, missing_visual=0, missing_collision=0 |
| Collision strategy | PASS | fallbacks=0, requested=VisualMesh=11, effective=VisualMesh=11, urdf_refs=mesh=11 |
| STL reduction | PASS | stats_rows=11, high_estimate_errors=0, ratios=0=11 |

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
| mesh_manifest_rows | 11 |
| requested_collision_strategies | VisualMesh=11 |
| effective_collision_strategies | VisualMesh=11 |
| collision_urdf_refs | mesh=11 |
| stl_reduction_ratios | 0=11 |
| stl_quality_settings | coarse=11 |

## ROS 2 URDF

- File: E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\urdf\robot.urdf
- Exists: true
- XML parse: OK
- Root is robot: true
- Robot name: robot_
- Links: 11
- Joints: 10
- Duplicate link names: none
- Duplicate joint names: none
- Mesh references: 22
- Missing mesh references: 0

## Package Files

| Item | Status | Required | Path |
| --- | --- | --- | --- |
| ROS 2 package directory | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\ |
| ROS 2 package.xml | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\package.xml |
| ROS 2 CMakeLists.txt | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\CMakeLists.txt |
| ROS 2 URDF | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\urdf\robot.urdf |
| ROS 2 config directory | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\config\ |
| ROS 2 display.launch.py | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\launch\display.launch.py |
| ROS 2 gazebo.launch.py | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\launch\gazebo.launch.py |
| ROS 2 meshes directory | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\meshes\ |
| ROS 2 visual meshes directory | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\meshes\visual |
| ROS 2 visual mesh files | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\meshes\visual |
| ROS 2 collision meshes directory | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\meshes\collision |
| ROS 2 collision mesh files | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\meshes\collision |
| ROS 2 inertial validation CSV | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\config\inertial_validation.csv |
| ROS 2 mesh manifest CSV | OK | yes | E:\Download\rl\wheelleg_ds\urdf\ROS2\wheelleg_urdf\config\mesh_manifest.csv |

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

- Mesh manifest rows: 11
- Visual meshes present: 11/11
- Collision meshes present: 11/11
- Visual mesh bytes: 3537824
- Collision mesh bytes: 3537824
- Visual STL triangles: 70738
- Collision STL triangles: 70738
- Average collision mesh byte reduction vs visual: 0%
- Average collision mesh triangle reduction vs visual: 0%
- Baseline estimated visual STL bytes: 2952624
- Baseline estimated visual STL triangles: 59034
- Estimated visual STL bytes: 2952624
- Estimated visual STL triangles: 59034
- Requested STL reduction ratios: 0=11
- STL quality settings: coarse=11
- Average estimated STL reduction: 0%
- Average actual STL reduction: -40.41%
- Requested collision strategies: VisualMesh=11
- Effective collision strategies: VisualMesh=11
- Collision URDF refs: mesh=11
- Collision strategy fallbacks: 0
- CSV: config/mesh_manifest.csv

## STL Reduction Details

| Link | Quality | Ratio | Custom | Deviation (m) | Angle tolerance (rad) | Baseline est. bytes | Baseline est. triangles | Estimated bytes | Estimated triangles | Actual visual bytes | Actual visual triangles | Estimate error | Estimated reduction | Actual reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base_link | coarse | 0 | false | 0.000327676034535125 | 0.5235987755983 | 1876984 | 37538 | 1876984 | 37538 | 2054184 | 41082 | -8.63% | 0% | -9.44% |
| thigh_link_1 | coarse | 0 | false | 0.00015890797212778 | 0.5235987755983 | 154284 | 3084 | 154284 | 3084 | 160184 | 3202 | -3.69% | 0% | -3.83% |
| calf_link_1 | coarse | 0 | false | 0.000255628699834013 | 0.5235987755983 | 88484 | 1768 | 88484 | 1768 | 143684 | 2872 | -38.44% | 0% | -62.44% |
| wheel_link_1 | coarse | 0 | false | 0.000159951453711948 | 0.5235987755983 | 105184 | 2102 | 105184 | 2102 | 119884 | 2396 | -12.27% | 0% | -13.99% |
| thigh_link_2 | coarse | 0 | false | 0.000157686441810886 | 0.5235987755983 | 100984 | 2018 | 100984 | 2018 | 150184 | 3002 | -32.78% | 0% | -48.76% |
| calf_link_2 | coarse | 0 | false | 0.000253809862087899 | 0.5235987755983 | 89084 | 1780 | 89084 | 1780 | 167884 | 3356 | -46.96% | 0% | -88.54% |
| thigh_link_3 | coarse | 0 | false | 0.000158341571173819 | 0.5235987755983 | 154284 | 3084 | 154284 | 3084 | 160184 | 3202 | -3.69% | 0% | -3.83% |
| calf_link_3 | coarse | 0 | false | 0.000255453144951249 | 0.5235987755983 | 89284 | 1784 | 89284 | 1784 | 143684 | 2872 | -37.88% | 0% | -60.99% |
| wheel_link_2 | coarse | 0 | false | 0.000171174411036731 | 0.5235987755983 | 104084 | 2080 | 104084 | 2080 | 119884 | 2396 | -13.19% | 0% | -15.19% |
| thigh_link_4 | coarse | 0 | false | 0.000160671763741147 | 0.5235987755983 | 100984 | 2018 | 100984 | 2018 | 150184 | 3002 | -32.78% | 0% | -48.76% |
| calf_link_4 | coarse | 0 | false | 0.00025360571616483 | 0.5235987755983 | 88984 | 1778 | 88984 | 1778 | 167884 | 3356 | -47.02% | 0% | -88.75% |

## Collision Strategies

| Link | Requested | Effective | Geometry | URDF collision ref | Notes | Collision artifact exists | Collision artifact bytes | Collision artifact triangles | Byte reduction vs visual | Triangle reduction vs visual | Collision artifact URI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base_link | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/base_link.STL | ok | true | 2054184 | 41082 | 0% | 0% | package://wheelleg_urdf/meshes/collision/base_link.STL |
| thigh_link_1 | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/thigh_link_1.STL | ok | true | 160184 | 3202 | 0% | 0% | package://wheelleg_urdf/meshes/collision/thigh_link_1.STL |
| calf_link_1 | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/calf_link_1.STL | ok | true | 143684 | 2872 | 0% | 0% | package://wheelleg_urdf/meshes/collision/calf_link_1.STL |
| wheel_link_1 | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/wheel_link_1.STL | ok | true | 119884 | 2396 | 0% | 0% | package://wheelleg_urdf/meshes/collision/wheel_link_1.STL |
| thigh_link_2 | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/thigh_link_2.STL | ok | true | 150184 | 3002 | 0% | 0% | package://wheelleg_urdf/meshes/collision/thigh_link_2.STL |
| calf_link_2 | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/calf_link_2.STL | ok | true | 167884 | 3356 | 0% | 0% | package://wheelleg_urdf/meshes/collision/calf_link_2.STL |
| thigh_link_3 | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/thigh_link_3.STL | ok | true | 160184 | 3202 | 0% | 0% | package://wheelleg_urdf/meshes/collision/thigh_link_3.STL |
| calf_link_3 | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/calf_link_3.STL | ok | true | 143684 | 2872 | 0% | 0% | package://wheelleg_urdf/meshes/collision/calf_link_3.STL |
| wheel_link_2 | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/wheel_link_2.STL | ok | true | 119884 | 2396 | 0% | 0% | package://wheelleg_urdf/meshes/collision/wheel_link_2.STL |
| thigh_link_4 | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/thigh_link_4.STL | ok | true | 150184 | 3002 | 0% | 0% | package://wheelleg_urdf/meshes/collision/thigh_link_4.STL |
| calf_link_4 | VisualMesh | VisualMesh | visual_mesh_copy | package://wheelleg_urdf/meshes/collision/calf_link_4.STL | ok | true | 167884 | 3356 | 0% | 0% | package://wheelleg_urdf/meshes/collision/calf_link_4.STL |

## Findings

- None

