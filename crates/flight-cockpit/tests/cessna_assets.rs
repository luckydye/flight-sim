use cheet_scene::Assets;
use flight_cockpit::AircraftManifest;
use std::path::PathBuf;

#[test]
fn manifest_meshes_parse_in_engine_frame() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/cessna-172");
    let text = std::fs::read_to_string(dir.join("aircraft.json")).expect("read aircraft.json");
    let manifest: AircraftManifest = serde_json::from_str(&text).expect("parse manifest");
    let roles = [
        ("cockpit_shell", &manifest.cockpit_shell),
        ("exterior", &manifest.exterior),
        ("yoke_l", &manifest.yoke_l),
        ("yoke_r", &manifest.yoke_r),
        ("throttle", &manifest.throttle),
        ("mixture", &manifest.mixture),
        ("flaps", &manifest.flaps),
        ("trim_wheel", &manifest.trim_wheel),
        ("pedals_l", &manifest.pedals_l),
        ("pedals_r", &manifest.pedals_r),
        ("needle_asi", &manifest.needle_asi),
        ("needle_alt", &manifest.needle_alt),
        ("needle_vsi", &manifest.needle_vsi),
        ("needle_tach", &manifest.needle_tach),
        ("needle_hdg", &manifest.needle_hdg),
        ("att_ball", &manifest.att_ball),
        ("turn_plane", &manifest.turn_plane),
    ];
    let mut assets = Assets::new(&dir);
    let mut bounds = Vec::new();
    for (role, spec) in roles {
        let spec = spec.as_ref().unwrap_or_else(|| panic!("{role} is missing from aircraft.json"));
        let stem = spec.mesh.strip_suffix(".cheetmesh").unwrap_or(&spec.mesh);
        let path = dir.join(format!("{stem}.cheetmesh"));
        assert!(path.is_file(), "{role}: {} is missing", path.display());
        let mesh = assets.mesh(stem).unwrap_or_else(|e| panic!("{role}: {e}"));
        assert_eq!(mesh.flags, 0, "{role} should be a static part mesh");
        assert!(!mesh.vertices.is_empty(), "{role} has no vertices");
        assert!(!mesh.indices.is_empty(), "{role} has no triangles");
        assert!(mesh.indices.len() % 3 == 0);
        assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices.len()));
        assert!(mesh.bounds.iter().all(|v| v.is_finite()), "{role} bounds are not finite");
        assert!(mesh.bounds[0] <= mesh.bounds[3]);
        assert!(mesh.bounds[1] <= mesh.bounds[4]);
        assert!(mesh.bounds[2] <= mesh.bounds[5]);
        assert!(!mesh.materials.is_empty(), "{role} has no PBR materials");
        bounds.push((role, mesh.bounds));
    }

    // Coordinate convention checks from assets/cessna-172/README.md.
    let shell = bounds.iter().find(|entry| entry.0 == "cockpit_shell").unwrap().1;
    assert!(shell[0] < 0.0 && 0.0 < shell[3], "pilot eye X=0 must lie inside the cabin");
    assert!(shell[1] < 0.0 && 0.0 < shell[4], "pilot eye Y=0 must lie inside the cabin");
    assert!(shell[2] < 0.0 && 0.0 < shell[5], "pilot eye Z=0 must lie inside the cabin");
    let exterior = bounds.iter().find(|entry| entry.0 == "exterior").unwrap().1;
    let wingspan = exterior[3] - exterior[0];
    assert!((wingspan - 11.0).abs() < 0.35, "wingspan was {wingspan}");
    assert!(exterior[2] < -2.0, "nose must extend along -Z");
    assert!(exterior[5] > 5.0, "tail must extend along +Z");
}
