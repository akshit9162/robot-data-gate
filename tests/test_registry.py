from rdgate.registry import load_registry


def test_aliases_resolve_case_insensitively():
    reg = load_registry()
    assert reg.resolve("Franka").id == "franka_panda"
    assert reg.resolve("panda").id == "franka_panda"
    assert reg.resolve("SO100").id == "so100"


def test_unknown_robot_type_resolves_to_none():
    assert load_registry().resolve("hovercraft") is None


def test_canonical_joint_lookup_strips_arm_prefixes():
    so100 = load_registry().resolve("so100")
    assert so100 is not None
    assert so100.canonical_joint("main_shoulder_pan") == "shoulder_pan"
    assert so100.canonical_joint("shoulder_pan.pos") == "shoulder_pan"
    assert so100.canonical_joint("left_waist") is None


def test_newer_lerobot_so_follower_label_resolves():
    assert load_registry().resolve("so_follower") is not None


def test_widowx_allows_bridge_padded_state():
    assert 8 in load_registry().resolve("widowx").dims
