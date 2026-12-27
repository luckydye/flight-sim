use cheet_scene::Assets;
use flight_cockpit::assets::{AircraftManifest, PartKind};
use std::path::PathBuf;

#[test]
fn manifest_meshes_parse_in_engine_frame() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/cessna-172");
    let text = std::fs::read_to_string(dir.join("aircraft.json")).expect("read aircraft.json");
    let manifest: AircraftManifest = serde_json::from_str(&text).expect("parse manifest");
    let mut assets = Assets::new(&dir);
    let mut bounds = Vec::new();
    for (role, spec) in manifest.parts() {
        let stem = &spec.mesh;
        let mesh = assets.mesh(stem).unwrap_or_else(|e| panic!("{role:?}: {e}"));
        assert_eq!(mesh.flags, 0, "{role:?} should be a static part mesh");
        assert!(!mesh.vertices.is_empty(), "{role:?} has no vertices");
        assert!(!mesh.indices.is_empty(), "{role:?} has no triangles");
        assert!(mesh.indices.len() % 3 == 0);
        assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices.len()));
        assert!(mesh.bounds.iter().all(|v| v.is_finite()), "{role:?} bounds are not finite");
        assert!(mesh.bounds[0] <= mesh.bounds[3]);
        assert!(mesh.bounds[1] <= mesh.bounds[4]);
        assert!(mesh.bounds[2] <= mesh.bounds[5]);
        assert!(!mesh.materials.is_empty(), "{role:?} has no PBR materials");
        bounds.push((role, mesh.bounds));
    }

    // Coordinate convention checks from assets/cessna-172/README.md.
    let of = |kind: PartKind| bounds.iter().find(|entry| entry.0 == kind).unwrap().1;
    let shell = of(PartKind::CockpitShell);
    assert!(shell[0] < 0.0 && 0.0 < shell[3], "pilot eye X=0 must lie inside the cabin");
    assert!(shell[1] < 0.0 && 0.0 < shell[4], "pilot eye Y=0 must lie inside the cabin");
    assert!(shell[2] < 0.0 && 0.0 < shell[5], "pilot eye Z=0 must lie inside the cabin");
    let airframe = of(PartKind::Airframe);
    let wingspan = airframe[3] - airframe[0];
    assert!((wingspan - 11.0).abs() < 0.1, "wingspan was {wingspan}");
    let exterior = of(PartKind::Exterior);
    assert!(exterior[2] < -1.9, "nose must extend along -Z");
    assert!(exterior[5] > 5.0, "tail must extend along +Z");
}
