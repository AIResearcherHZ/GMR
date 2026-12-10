import pathlib

HERE = pathlib.Path(__file__).parent
IK_CONFIG_ROOT = HERE / "ik_configs"
ASSET_ROOT = HERE / ".." / "assets"
LV1_ASSET_ROOT = ASSET_ROOT / "Semi_Taks_LV1"

ROBOT_XML_DICT = {
    "unitree_g1": ASSET_ROOT / "unitree_g1" / "g1_mocap_29dof.xml",
    "unitree_g1_with_hands": ASSET_ROOT
    / "unitree_g1"
    / "g1_mocap_29dof_with_hands.xml",
    "unitree_h1": ASSET_ROOT / "unitree_h1" / "h1.xml",
    "unitree_h1_2": ASSET_ROOT / "unitree_h1_2" / "h1_2_handless.xml",
    "unitree_h2": ASSET_ROOT / "unitree_h2" / "h2_mocap.xml",
    "booster_t1": ASSET_ROOT / "booster_t1" / "T1_serial.xml",
    "booster_t1_29dof": ASSET_ROOT / "booster_t1_29dof" / "t1_mocap.xml",
    "stanford_toddy": ASSET_ROOT / "stanford_toddy" / "toddy_mocap.xml",
    "fourier_n1": ASSET_ROOT / "fourier_n1" / "n1_mocap.xml",
    "engineai_pm01": ASSET_ROOT / "engineai_pm01" / "pm_v2.xml",
    "kuavo_s45": ASSET_ROOT / "kuavo_s45" / "biped_s45_collision.xml",
    "hightorque_hi": ASSET_ROOT / "hightorque_hi" / "hi_25dof.xml",
    "galaxea_r1pro": ASSET_ROOT / "galaxea_r1pro" / "r1_pro.xml",
    "berkeley_humanoid_lite": ASSET_ROOT / "berkeley_humanoid_lite" / "bhl_scene.xml",
    "booster_k1": ASSET_ROOT / "booster_k1" / "K1_serial.xml",
    "pnd_adam_lite": ASSET_ROOT / "pnd_adam_lite" / "scene.xml",
    "tienkung": ASSET_ROOT / "tienkung" / "mjcf" / "tienkung.xml",
    "pal_talos": ASSET_ROOT / "pal_talos" / "talos.xml",
    "fourier_gr3": ASSET_ROOT
    / "fourier_gr3v2_1_1"
    / "mjcf"
    / "gr3v2_1_1_dummy_hand.xml",
    "taks_t1": ASSET_ROOT / "Taks_T1" / "Taks_T1.xml",
    "semi_taks_t1": ASSET_ROOT / "Semi_Taks_T1" / "Semi_Taks_T1.xml",
    "semi_taks_lv1": LV1_ASSET_ROOT / "scene_Semi_Taks_LV1.xml",
    "semi_taks_lv1_chassis": LV1_ASSET_ROOT / "scene_Semi_Taks_LV1_chassis.xml",
}

IK_CONFIG_DICT = {
    # offline data
    "smplx": {
        "unitree_g1": IK_CONFIG_ROOT / "smplx_to_g1.json",
        "unitree_g1_with_hands": IK_CONFIG_ROOT / "smplx_to_g1.json",
        "unitree_h1": IK_CONFIG_ROOT / "smplx_to_h1.json",
        "unitree_h1_2": IK_CONFIG_ROOT / "smplx_to_h1_2.json",
        "booster_t1": IK_CONFIG_ROOT / "smplx_to_t1.json",
        "booster_t1_29dof": IK_CONFIG_ROOT / "smplx_to_t1_29dof.json",
        "stanford_toddy": IK_CONFIG_ROOT / "smplx_to_toddy.json",
        "fourier_n1": IK_CONFIG_ROOT / "smplx_to_n1.json",
        "engineai_pm01": IK_CONFIG_ROOT / "smplx_to_pm01.json",
        "kuavo_s45": IK_CONFIG_ROOT / "smplx_to_kuavo.json",
        "hightorque_hi": IK_CONFIG_ROOT / "smplx_to_hi.json",
        "galaxea_r1pro": IK_CONFIG_ROOT / "smplx_to_r1pro.json",
        "berkeley_humanoid_lite": IK_CONFIG_ROOT / "smplx_to_bhl.json",
        "booster_k1": IK_CONFIG_ROOT / "smplx_to_k1.json",
        "pnd_adam_lite": IK_CONFIG_ROOT / "smplx_to_adam.json",
        "tienkung": IK_CONFIG_ROOT / "smplx_to_tienkung.json",
        "fourier_gr3": IK_CONFIG_ROOT / "smplx_to_gr3.json",
        "taks_t1": IK_CONFIG_ROOT / "smplx_to_taks_t1.json",
        "semi_taks_t1": IK_CONFIG_ROOT / "smplx_to_semi_taks_t1.json",
        "semi_taks_lv1": IK_CONFIG_ROOT / "smplx_to_semi_taks_lv1.json",
        "semi_taks_lv1_chassis": IK_CONFIG_ROOT / "smplx_to_semi_taks_lv1_chassis.json",
    },
    "bvh_lafan1": {
        "unitree_g1": IK_CONFIG_ROOT / "bvh_lafan1_to_g1.json",
        "unitree_g1_with_hands": IK_CONFIG_ROOT / "bvh_lafan1_to_g1.json",
        "unitree_h2": IK_CONFIG_ROOT / "bvh_lafan1_to_h2.json",
        "booster_t1_29dof": IK_CONFIG_ROOT / "bvh_lafan1_to_t1_29dof.json",
        "fourier_n1": IK_CONFIG_ROOT / "bvh_lafan1_to_n1.json",
        "stanford_toddy": IK_CONFIG_ROOT / "bvh_lafan1_to_toddy.json",
        "engineai_pm01": IK_CONFIG_ROOT / "bvh_lafan1_to_pm01.json",
        "pal_talos": IK_CONFIG_ROOT / "bvh_to_talos.json",
        "taks_t1": IK_CONFIG_ROOT / "bvh_lafan1_to_taks_t1.json",
        "semi_taks_lv1": IK_CONFIG_ROOT / "bvh_lafan1_to_semi_taks_lv1.json",
        "semi_taks_lv1_chassis": IK_CONFIG_ROOT
        / "bvh_lafan1_to_semi_taks_lv1_chassis.json",
    },
    "bvh_mixamo": {
        "unitree_g1": IK_CONFIG_ROOT / "bvh_mixamo_to_g1.json",
        "unitree_g1_with_hands": IK_CONFIG_ROOT / "bvh_mixamo_to_g1.json",
        "taks_t1": IK_CONFIG_ROOT / "bvh_mixamo_to_taks_t1.json",
        "semi_taks_t1": IK_CONFIG_ROOT / "bvh_mixamo_to_semi_taks_t1.json",
        "semi_taks_lv1": IK_CONFIG_ROOT / "bvh_mixamo_to_semi_taks_lv1.json",
        "semi_taks_lv1_chassis": IK_CONFIG_ROOT
        / "bvh_mixamo_to_semi_taks_lv1_chassis.json",
    },
    "bvh_nokov": {
        "unitree_g1": IK_CONFIG_ROOT / "bvh_nokov_to_g1.json",
        "taks_t1": IK_CONFIG_ROOT / "bvh_nokov_to_taks_t1.json",
    },
    "bvh_xsens": {
        "unitree_g1": IK_CONFIG_ROOT / "bvh_xsens_to_g1.json",
        "unitree_h1_2": IK_CONFIG_ROOT / "bvh_xsens_to_h1_2.json",
        "taks_t1": IK_CONFIG_ROOT / "bvh_xsens_to_taks_t1.json",
    },
    "fbx": {
        "unitree_g1": IK_CONFIG_ROOT / "fbx_to_g1.json",
        "unitree_g1_with_hands": IK_CONFIG_ROOT / "fbx_to_g1.json",
        "taks_t1": IK_CONFIG_ROOT / "fbx_to_taks_t1.json",
    },
    "fbx_offline": {
        "unitree_g1": IK_CONFIG_ROOT / "fbx_offline_to_g1.json",
        "taks_t1": IK_CONFIG_ROOT / "fbx_offline_to_taks_t1.json",
    },
    "xrobot": {
        "unitree_g1": IK_CONFIG_ROOT / "xrobot_to_g1.json",
        "taks_t1": IK_CONFIG_ROOT / "xrobot_to_taks_t1.json",
    },
    "xsens_mvn": {
        "unitree_g1": IK_CONFIG_ROOT / "xsens_mvn_to_g1.json",
    },
}


ROBOT_BASE_DICT = {
    "unitree_g1": "pelvis",
    "unitree_g1_with_hands": "pelvis",
    "unitree_h1": "pelvis",
    "unitree_h1_2": "pelvis",
    "unitree_h2": "pelvis",
    "booster_t1": "Waist",
    "booster_t1_29dof": "Waist",
    "stanford_toddy": "waist_link",
    "fourier_n1": "base_link",
    "engineai_pm01": "LINK_BASE",
    "kuavo_s45": "base_link",
    "hightorque_hi": "base_link",
    "galaxea_r1pro": "torso_link4",
    "berkeley_humanoid_lite": "imu_2",
    "booster_k1": "Trunk",
    "pnd_adam_lite": "pelvis",
    "tienkung": "Base_link",
    "pal_talos": "base_link",
    "fourier_gr3": "base_link",
    "taks_t1": "pelvis",
    "semi_taks_t1": "torso_link",
    "semi_taks_lv1": "waist_roll_link",
    "semi_taks_lv1_chassis": "base_link",
}

VIEWER_CAM_DISTANCE_DICT = {
    "unitree_g1": 2.0,
    "unitree_g1_with_hands": 2.0,
    "unitree_h1": 3.0,
    "unitree_h1_2": 3.0,
    "unitree_h2": 3.0,
    "booster_t1": 2.0,
    "booster_t1_29dof": 2.0,
    "stanford_toddy": 1.0,
    "fourier_n1": 2.0,
    "engineai_pm01": 2.0,
    "kuavo_s45": 3.0,
    "hightorque_hi": 2.0,
    "galaxea_r1pro": 3.0,
    "berkeley_humanoid_lite": 2.0,
    "booster_k1": 2.0,
    "pnd_adam_lite": 3.0,
    "tienkung": 3.0,
    "pal_talos": 3.0,
    "fourier_gr3": 2.0,
    "taks_t1": 2.0,
    "semi_taks_t1": 2.5,
    "semi_taks_lv1": 2.0,
    "semi_taks_lv1_chassis": 2.5,
}

for model_name in ("MetalBrew_LV1_Dual_Arm", "Semi_MetalBrew_LV1"):
    ROBOT_XML_DICT[model_name] = ASSET_ROOT / model_name / f"scene_{model_name}.xml"
    ROBOT_BASE_DICT[model_name] = "base_link"
    VIEWER_CAM_DISTANCE_DICT[model_name] = 1.35
    for source in ("smplx", "bvh_lafan1", "bvh_mixamo"):
        IK_CONFIG_DICT[source][model_name] = IK_CONFIG_ROOT / f"{source}_to_{model_name}.json"
