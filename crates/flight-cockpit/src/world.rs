//! The world around the airfield, built once: terrain shaped by
//! `flight_core::terrain` and coloured by what grows there, the lake, forest,
//! villages and roads, and the airfield. Each is an asset mesh in world
//! coordinates, placed every frame by the floating origin (shifted by the
//! aircraft's position) rather than rebuilt.
use crate::geometry::{
    build_world_airport_landmarks, build_world_markings, build_world_runway, build_world_side_objects,
    push_ground_rect, Pose, C_TAXIWAY, C_YELLOW, RUNWAY_FAR_Z, RUNWAY_NEAR_Z,
};
use cheet_renderer::{AssetInstance, AssetVertex, DrawRange, Material, Renderer, Vertex};
use flight_core::terrain::{
    fbm, field_distance, ground_height, ground_normal, hash, lake_distance, LAKE_CENTER, LAKE_LEVEL,
    LAKE_RADII, TERRAIN_HALF_EXTENT,
};
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::TAU;

/// Terrain cell size: fields are whole numbers of cells.
const CELL: f32 = 100.0;
/// Trees stand this far from the airfield at most, a grid this fine.
const TREE_RADIUS: f32 = 5_500.0;
const TREE_SPACING: f32 = 34.0;
/// Fields: blocks of cells, each sown with one crop.
const FIELD_SIZE: (f32, f32) = (400.0, 300.0);
/// Villages: centre, and how many houses.
const VILLAGES: [((f32, f32), u32); 5] = [
    ((1_600.0, -2_900.0), 46),
    ((-2_400.0, 1_900.0), 38),
    ((3_600.0, -300.0), 30),
    ((-1_500.0, -4_600.0), 34),
    ((-4_200.0, -1_200.0), 24),
];
/// The highway runs north-south east of the field.
const HIGHWAY_X: f32 = 650.0;

// sRGB albedo, as the renderer reads vertex colour.
const MEADOW: Vec3 = Vec3::new(0.40, 0.50, 0.24);
const PASTURE: Vec3 = Vec3::new(0.46, 0.56, 0.28);
const WHEAT: Vec3 = Vec3::new(0.70, 0.61, 0.36);
const BARLEY: Vec3 = Vec3::new(0.60, 0.58, 0.33);
const SOIL: Vec3 = Vec3::new(0.43, 0.33, 0.23);
const RAPESEED: Vec3 = Vec3::new(0.74, 0.70, 0.22);
const FOREST_FLOOR: Vec3 = Vec3::new(0.20, 0.29, 0.14);
const ROCK: Vec3 = Vec3::new(0.46, 0.44, 0.40);
const ALPINE: Vec3 = Vec3::new(0.38, 0.43, 0.27);
const MOWN: Vec3 = Vec3::new(0.38, 0.52, 0.22);
const SHORE: Vec3 = Vec3::new(0.44, 0.40, 0.30);
const CONIFER: Vec3 = Vec3::new(0.12, 0.22, 0.11);
const BROADLEAF: Vec3 = Vec3::new(0.20, 0.31, 0.13);
const ROAD: Vec3 = Vec3::new(0.25, 0.25, 0.26);
const WALLS: [Vec3; 4] = [
    Vec3::new(0.86, 0.82, 0.74),
    Vec3::new(0.80, 0.74, 0.62),
    Vec3::new(0.90, 0.88, 0.84),
    Vec3::new(0.74, 0.70, 0.66),
];
const ROOFS: [Vec3; 3] = [Vec3::new(0.58, 0.24, 0.16), Vec3::new(0.42, 0.20, 0.15), Vec3::new(0.30, 0.30, 0.32)];

/// The world's meshes, registered with the renderer.
pub struct World {
    meshes: Vec<u32>,
}

/// Triangles by material, as one asset mesh draws them.
#[derive(Default)]
struct Mesh {
    /// Per material: vertices, as triangles.
    parts: Vec<Vec<AssetVertex>>,
}

impl Mesh {
    fn tri(&mut self, material: usize, corners: [Vec3; 3], normals: [Vec3; 3], color: Vec3) {
        if self.parts.len() <= material {
            self.parts.resize_with(material + 1, Vec::new);
        }
        for (p, n) in corners.into_iter().zip(normals) {
            self.parts[material].push(AssetVertex {
                position: p.to_array(),
                normal: n.to_array(),
                color: color.to_array(),
                material: 0.0,
                uv: [0.0; 2],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }

    /// A flat triangle, facing the way its winding says (counter-clockwise).
    fn flat(&mut self, material: usize, corners: [Vec3; 3], color: Vec3) {
        let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]).normalize_or(Vec3::Y);
        self.tri(material, corners, [normal; 3], color);
    }

    fn quad(&mut self, material: usize, [a, b, c, d]: [Vec3; 4], color: Vec3) {
        self.flat(material, [a, b, c], color);
        self.flat(material, [a, c, d], color);
    }

    /// Greybox geometry (the airfield's builders), as it is.
    fn greybox(&mut self, vertices: &[Vertex]) {
        for t in vertices.chunks_exact(3) {
            let p = t.iter().map(|v| Vec3::from_array(v.position)).collect::<Vec<_>>();
            let n = t.iter().map(|v| Vec3::from_array(v.normal)).collect::<Vec<_>>();
            self.tri(0, [p[0], p[1], p[2]], [n[0], n[1], n[2]], Vec3::from_array(t[0].color));
        }
    }

    fn upload(self, renderer: &mut Renderer, materials: &[Material]) -> Result<u32, String> {
        let mut vertices = Vec::new();
        let mut ranges = Vec::new();
        for (material, part) in self.parts.into_iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            ranges.push(DrawRange { first: vertices.len() as u32, count: part.len() as u32, material });
            vertices.extend(part);
        }
        let indices: Vec<u32> = (0..vertices.len() as u32).collect();
        let mesh = renderer.create_asset_mesh(&vertices, &indices, &ranges, materials)?.untraced();
        let id = crate::assets::next_mesh_id();
        renderer.set_instance_mesh(id, mesh)?;
        Ok(id)
    }
}

impl World {
    /// The world at place (a folder of assets/terrain, made by
    /// tools/fetch_terrain.py), or the generated one without.
    pub fn build(renderer: &mut Renderer, place: Option<&str>) -> Result<Self, String> {
        match place {
            Some(place) => Self::real(renderer, place),
            None => Self::generated(renderer),
        }
    }

    /// Real terrain and imagery, with the runway's paint over it.
    fn real(renderer: &mut Renderer, place: &str) -> Result<Self, String> {
        let dir = std::path::Path::new("assets/terrain").join(place);
        let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("{}: {e} (run tools/fetch_terrain.py -- {place})", dir.join(name).display()));
        let info: serde_json::Value = serde_json::from_slice(&read("place.json")?).map_err(|e| e.to_string())?;
        let number = |key: &str| info[key].as_f64().ok_or(format!("place.json: no {key}"));
        let size = number("size")? as usize;
        let heights = read("heights.bin")?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        flight_core::terrain::use_heightfield(flight_core::terrain::Heightfield {
            size,
            step: number("step")? as f32,
            half_extent: number("half_extent")? as f32,
            heights,
        });
        let mut meshes = Vec::new();
        // The chunks, then the sharp patches around the airport cut out of them.
        let detail = info["detail"].as_u64().unwrap_or(0) as usize;
        let files = (0..number("chunks")? as usize)
            .map(|i| format!("terrain-{i}.cheetmesh"))
            .chain((0..detail).map(|i| format!("detail-{i}.cheetmesh")));
        for name in files {
            let file = read(&name)?;
            let mesh = cheet_scene::cheetmesh::decode(&file, &mut |name| Err(format!("no library {name}")))?;
            let id = crate::assets::next_mesh_id();
            renderer.set_instance_mesh(id, mesh.upload(renderer)?.untraced())?;
            meshes.push(id);
        }
        // Only the runway's paint: the imagery has the paving, taxiways,
        // aprons and buildings.
        let mut out = Vec::new();
        build_world_markings(&mut out, Pose::IDENTITY);
        let mut airfield = Mesh::default();
        airfield.greybox(&out);
        meshes.push(airfield.upload(renderer, &[Material { roughness: 0.95, ..Default::default() }])?);
        if let (Ok(map), Some(half), Some(cell)) = (
            read("forest.bin"),
            info["forest"]["half_extent"].as_f64(),
            info["forest"]["cell"].as_f64(),
        ) {
            let forest = ForestMap { half: half as f32, cell: cell as f32, size: ((2.0 * half / cell).round()) as usize, map };
            let mut trees = Mesh::default();
            let count = grow_forest(&forest, &mut trees);
            eprintln!("Forest: {count} trees");
            meshes.push(trees.upload(renderer, &[Material { roughness: 0.9, double_sided: false, ..Default::default() }])?);
        }
        Ok(Self { meshes })
    }

    fn generated(renderer: &mut Renderer) -> Result<Self, String> {
        let ground = || Material { roughness: 0.95, double_sided: false, ..Default::default() };
        let water = Material { water: true, base_color: [0.05, 0.15, 0.18, 1.0], roughness: 0.05, ..Default::default() };
        let mut meshes = Vec::new();
        let mut terrain = Mesh::default();
        build_terrain(&mut terrain);
        build_lake(&mut terrain);
        meshes.push(terrain.upload(renderer, &[ground(), water])?);
        let mut scenery = Mesh::default();
        build_forest(&mut scenery);
        build_villages(&mut scenery);
        build_roads(&mut scenery);
        meshes.push(scenery.upload(renderer, &[ground()])?);
        let mut airfield = Mesh::default();
        build_airfield(&mut airfield);
        // The greybox builders' winding is not to be trusted.
        meshes.push(airfield.upload(renderer, &[Material { double_sided: true, ..ground() }])?);
        Ok(Self { meshes })
    }

    /// The world's instances, shifted so the aircraft is at the origin.
    pub fn instances(&self, aircraft: Vec3, out: &mut Vec<AssetInstance>) {
        let transform = Mat4::from_translation(-aircraft).to_cols_array();
        out.extend(self.meshes.iter().map(|&mesh| AssetInstance::new(mesh, transform)));
    }
}

/// Where woodland is, read from a place's imagery: per cell, the share of it
/// that looks wooded, 0 to 255.
struct ForestMap {
    half: f32,
    cell: f32,
    size: usize,
    map: Vec<u8>,
}

impl ForestMap {
    fn density(&self, x: f32, z: f32) -> f32 {
        let (cx, cz) = ((x + self.half) / self.cell, (z + self.half) / self.cell);
        if cx < 0.0 || cz < 0.0 || cx >= self.size as f32 || cz >= self.size as f32 {
            return 0.0;
        }
        f32::from(self.map[cz as usize * self.size + cx as usize]) / 255.0
    }
}

/// Spruce, larch and pine at Alpine colours, sRGB.
// Real needles reflect 5-10% of light: darker still, and the sky's
// reflection is all a crown shows.
const NEEDLES: [Vec3; 3] = [Vec3::new(0.20, 0.30, 0.14), Vec3::new(0.25, 0.33, 0.14), Vec3::new(0.17, 0.26, 0.15)];

/// Trees on the forest map: dense near the airfield, where they are seen up
/// close, sparser and larger further out, where the imagery's own colour
/// carries the woods and the trees give them relief. Tile by tile, so each
/// stretch of the mesh's index buffer is one patch of ground the renderer
/// can cull. Returns how many it grew.
fn grow_forest(forest: &ForestMap, mesh: &mut Mesh) -> usize {
    const TILE: f32 = 500.0;
    let tiles = (2.0 * forest.half / TILE) as i32;
    let mut count = 0;
    for tz in 0..tiles {
        for tx in 0..tiles {
            let (x0, z0) = (tx as f32 * TILE - forest.half, tz as f32 * TILE - forest.half);
            let centre = Vec3::new(x0 + TILE * 0.5, 0.0, z0 + TILE * 0.5);
            let far = (centre.length() - 3_000.0).max(0.0) / 5_000.0;
            let spacing = 11.0 + 13.0 * far.min(1.0);
            let steps = (TILE / spacing) as i32;
            for iz in 0..steps {
                for ix in 0..steps {
                    let (gx, gz) = (tx * 1000 + ix, tz * 1000 + iz);
                    let jitter = |seed| (hash(gx, gz, seed) - 0.5) * spacing;
                    let x = x0 + (ix as f32 + 0.5) * spacing + jitter(3);
                    let z = z0 + (iz as f32 + 0.5) * spacing + jitter(5);
                    if hash(gx, gz, 7) >= forest.density(x, z) {
                        continue;
                    }
                    let base = Vec3::new(x, ground_height(x, z) - 0.4, z);
                    let tall = (14.0 + 14.0 * hash(gx, gz, 11)) * (1.0 + 0.4 * far.min(1.0));
                    let color = NEEDLES[(hash(gx, gz, 13) * 3.0) as usize % 3] * (0.8 + 0.4 * hash(gx, gz, 17));
                    push_conifer(mesh, base, tall * 0.2, tall, hash(gx, gz, 19) * TAU, color);
                    count += 1;
                }
            }
        }
    }
    count
}

/// A conifer as a five-sided cone, crown to the ground: no trunk, no
/// underside, which nothing sees.
fn push_conifer(mesh: &mut Mesh, base: Vec3, radius: f32, height: f32, turn: f32, color: Vec3) {
    let sides = 5;
    let top = base + Vec3::Y * height;
    let skirt = base + Vec3::Y * (height * 0.12);
    let ring = |i: usize| {
        let a = turn + TAU * i as f32 / sides as f32;
        skirt + Vec3::new(a.cos() * radius, 0.0, a.sin() * radius)
    };
    let out = |v: Vec3| ((v - skirt).normalize() + Vec3::Y * 0.35).normalize();
    for i in 0..sides {
        let (p, q) = (ring(i), ring(i + 1));
        mesh.tri(0, [top, q, p], [(out(p) + out(q)).normalize(), out(q), out(p)], color);
    }
}

/// What grows at (`x`, `z`), as the ground's colour.
fn land_color(x: f32, z: f32) -> Vec3 {
    let height = ground_height(x, z);
    let slope = 1.0 - ground_normal(x, z).y;
    // Mown grass around the runway, taxiway and apron.
    if (-70.0..200.0).contains(&x) && (RUNWAY_FAR_Z - 120.0..RUNWAY_NEAR_Z + 120.0).contains(&z) {
        return MOWN;
    }
    if lake_distance(x, z) < 1.15 {
        return SHORE;
    }
    if slope > 0.22 || height > 520.0 {
        return ROCK;
    }
    if height > 330.0 {
        return ALPINE.lerp(ROCK, ((height - 330.0) / 190.0).clamp(0.0, 1.0));
    }
    if is_forest(x, z) {
        return FOREST_FLOOR;
    }
    // A field: one crop over a block of cells.
    let (fx, fz) = ((x / FIELD_SIZE.0).floor() as i32, (z / FIELD_SIZE.1).floor() as i32);
    let crops = [MEADOW, PASTURE, WHEAT, BARLEY, SOIL, MEADOW, PASTURE, RAPESEED];
    let crop = crops[(hash(fx, fz, 3) * crops.len() as f32) as usize % crops.len()];
    crop * (0.92 + 0.12 * hash(fx, fz, 5))
}

/// Woods: on the hills, and in patches across the lowland.
fn is_forest(x: f32, z: f32) -> bool {
    if field_distance(x, z) < 250.0 || lake_distance(x, z) < 1.2 {
        return false;
    }
    let patches = fbm(x / 1_700.0 + 40.0, z / 1_700.0 - 13.0, 3);
    let height = ground_height(x, z);
    patches > 0.22 - (height / 400.0).clamp(0.0, 0.5) && height < 480.0
}

fn build_terrain(mesh: &mut Mesh) {
    let cells = (2.0 * TERRAIN_HALF_EXTENT / CELL) as i32;
    let corner = |ix: i32, iz: i32| {
        let (x, z) = (ix as f32 * CELL - TERRAIN_HALF_EXTENT, iz as f32 * CELL - TERRAIN_HALF_EXTENT);
        // Under the airfield the grass lies a little below the paving, so the
        // two never fight for the same depth seen from the air.
        let sink = 0.15 * (1.0 - (field_distance(x, z) / 200.0).min(1.0));
        (Vec3::new(x, ground_height(x, z) - sink, z), ground_normal(x, z))
    };
    // Heights and normals once per corner.
    let n = (cells + 1) as usize;
    let corners: Vec<(Vec3, Vec3)> = (0..=cells).flat_map(|iz| (0..=cells).map(move |ix| corner(ix, iz))).collect();
    for iz in 0..cells as usize {
        for ix in 0..cells as usize {
            let at = |dx: usize, dz: usize| corners[(iz + dz) * n + ix + dx];
            let [a, b, c, d] = [at(0, 0), at(0, 1), at(1, 1), at(1, 0)];
            let middle = (a.0 + c.0) * 0.5;
            let color = land_color(middle.x, middle.z);
            // Smooth normals, one colour a cell: fields keep their edges.
            mesh.tri(0, [a.0, b.0, c.0], [a.1, b.1, c.1], color);
            mesh.tri(0, [a.0, c.0, d.0], [a.1, c.1, d.1], color);
        }
    }
}

fn build_lake(mesh: &mut Mesh) {
    let centre = Vec3::new(LAKE_CENTER.0, LAKE_LEVEL, LAKE_CENTER.1);
    let sides = 48;
    // A little past the shore, under the land that rises from it.
    let rim = |i: usize| {
        let a = TAU * i as f32 / sides as f32;
        centre + Vec3::new(a.cos() * LAKE_RADII.0 * 1.25, 0.0, a.sin() * LAKE_RADII.1 * 1.25)
    };
    for i in 0..sides {
        mesh.tri(1, [centre, rim(i + 1), rim(i)], [Vec3::Y; 3], Vec3::ONE);
    }
}

fn build_forest(mesh: &mut Mesh) {
    let steps = (TREE_RADIUS / TREE_SPACING) as i32;
    for iz in -steps..=steps {
        for ix in -steps..=steps {
            let jitter = |seed| (hash(ix, iz, seed) - 0.5) * TREE_SPACING * 0.9;
            let (x, z) = (ix as f32 * TREE_SPACING + jitter(11), iz as f32 * TREE_SPACING + jitter(13));
            if x * x + (z + 600.0) * (z + 600.0) > TREE_RADIUS * TREE_RADIUS || !is_forest(x, z) {
                continue;
            }
            if hash(ix, iz, 19) < 0.18 {
                continue; // Clearings.
            }
            let base = Vec3::new(x, ground_height(x, z) - 0.5, z);
            let tall = 9.0 + 9.0 * hash(ix, iz, 23);
            let conifer = hash(ix, iz, 29) < 0.6;
            let color = if conifer { CONIFER } else { BROADLEAF } * (0.85 + 0.3 * hash(ix, iz, 31));
            let (radius, apex) = if conifer { (tall * 0.28, tall) } else { (tall * 0.42, tall * 0.85) };
            push_tree(mesh, base, radius, apex, hash(ix, iz, 37) * TAU, color);
        }
    }
}

/// A tree as a six-sided cone, its skirt a little off the ground.
fn push_tree(mesh: &mut Mesh, base: Vec3, radius: f32, height: f32, turn: f32, color: Vec3) {
    let sides = 6;
    let top = base + Vec3::Y * height;
    let skirt = base + Vec3::Y * (height * 0.18);
    let ring = |i: usize| {
        let a = turn + TAU * i as f32 / sides as f32;
        skirt + Vec3::new(a.cos() * radius, 0.0, a.sin() * radius)
    };
    for i in 0..sides {
        let (p, q) = (ring(i), ring(i + 1));
        // Cone normals lean out, so the crown shades round.
        let out = |v: Vec3| ((v - skirt).normalize() * 0.8 + Vec3::Y * 0.6).normalize();
        mesh.tri(0, [top, q, p], [(out(p) + out(q)).normalize(), out(q), out(p)], color);
        mesh.flat(0, [skirt, p, q], color * 0.6);
    }
    // The trunk under the skirt.
    let trunk = Vec3::new(0.30, 0.22, 0.15);
    let w = radius * 0.12;
    for (a, b) in [(Vec3::X, Vec3::Z), (Vec3::Z, -Vec3::X), (-Vec3::X, -Vec3::Z), (-Vec3::Z, Vec3::X)] {
        mesh.quad(0, [base + (a + b) * w, base + (a - b) * w, skirt + (a - b) * w, skirt + (a + b) * w], trunk);
    }
}

fn build_villages(mesh: &mut Mesh) {
    for (v, &((cx, cz), houses)) in VILLAGES.iter().enumerate() {
        let v = v as i32;
        // Houses along a main street and its side lanes, facing them.
        let street = hash(v, 0, 41) * TAU;
        let along = Vec3::new(street.cos(), 0.0, street.sin());
        let across = Vec3::new(-along.z, 0.0, along.x);
        for h in 0..houses as i32 {
            let lane = (h % 4) - 2;
            let slot = (h / 4) - (houses as i32 / 8);
            let spot = Vec3::new(cx, 0.0, cz)
                + along * (slot as f32 * 26.0 + (hash(v, h, 43) - 0.5) * 8.0)
                + across * (lane as f32 * 34.0 + 17.0 + (hash(v, h, 47) - 0.5) * 6.0);
            if lake_distance(spot.x, spot.z) < 1.3 || field_distance(spot.x, spot.z) < 120.0 {
                continue;
            }
            let ground = ground_height(spot.x, spot.z);
            let size = Vec3::new(9.0 + 5.0 * hash(v, h, 53), 3.0 + 3.0 * hash(v, h, 59), 7.0 + 3.0 * hash(v, h, 61));
            let wall = WALLS[(hash(v, h, 67) * 4.0) as usize % 4];
            let roof = ROOFS[(hash(v, h, 71) * 3.0) as usize % 3];
            push_house(mesh, Vec3::new(spot.x, ground - 0.5, spot.z), street, size, wall, roof);
        }
        // A church at the centre.
        let ground = ground_height(cx, cz);
        let base = Vec3::new(cx, ground - 0.5, cz);
        push_house(mesh, base, street, Vec3::new(22.0, 9.0, 11.0), WALLS[2], ROOFS[2]);
        let tower = base + along * 13.0;
        push_box(mesh, tower + Vec3::Y * 12.0, Vec3::new(3.0, 12.5, 3.0), street, WALLS[2]);
        let spire = tower + Vec3::Y * 24.0;
        for i in 0..4 {
            let a = street + TAU * i as f32 / 4.0 + TAU / 8.0;
            let b = a + TAU / 4.0;
            let corner = |t: f32| spire + Vec3::new(t.cos(), 0.0, t.sin()) * 4.2;
            mesh.flat(0, [spire + Vec3::Y * 13.0, corner(b), corner(a)], ROOFS[2]);
        }
    }
}

/// A box turned `yaw` about its centre's vertical.
fn push_box(mesh: &mut Mesh, centre: Vec3, half: Vec3, yaw: f32, color: Vec3) {
    let r = Quat::from_rotation_y(-yaw);
    let p = |x: f32, y: f32, z: f32| centre + r * Vec3::new(x * half.x, y * half.y, z * half.z);
    let faces = [
        [p(1., -1., -1.), p(1., 1., -1.), p(1., 1., 1.), p(1., -1., 1.)],
        [p(-1., -1., 1.), p(-1., 1., 1.), p(-1., 1., -1.), p(-1., -1., -1.)],
        [p(-1., -1., 1.), p(1., -1., 1.), p(1., 1., 1.), p(-1., 1., 1.)],
        [p(1., -1., -1.), p(-1., -1., -1.), p(-1., 1., -1.), p(1., 1., -1.)],
        [p(-1., 1., -1.), p(-1., 1., 1.), p(1., 1., 1.), p(1., 1., -1.)],
    ];
    for face in faces {
        mesh.quad(0, face, color);
    }
}

/// A house: walls and a gabled roof along its length.
fn push_house(mesh: &mut Mesh, base: Vec3, yaw: f32, size: Vec3, wall: Vec3, roof: Vec3) {
    let half = Vec3::new(size.x * 0.5, size.y * 0.5 + 0.25, size.z * 0.5);
    push_box(mesh, base + Vec3::Y * half.y, half, yaw, wall);
    let r = Quat::from_rotation_y(-yaw);
    let eave = base.y + size.y + 0.5;
    let p = |x: f32, y: f32, z: f32| Vec3::new(base.x, 0.0, base.z) + r * Vec3::new(x, 0.0, z) + Vec3::Y * y;
    let (hx, hz, over) = (half.x + 0.4, half.z + 0.5, 0.0);
    let ridge = eave + size.z * 0.45;
    let [fl, fr, bl, br] = [p(-hx, eave, hz + over), p(hx, eave, hz), p(-hx, eave, -hz), p(hx, eave, -hz)];
    let [rl, rr] = [p(-hx, ridge, 0.0), p(hx, ridge, 0.0)];
    mesh.quad(0, [fl, fr, rr, rl], roof);
    mesh.quad(0, [br, bl, rl, rr], roof);
    mesh.flat(0, [bl, fl, rl], wall);
    mesh.flat(0, [fr, br, rr], wall);
}

fn build_roads(mesh: &mut Mesh) {
    let highway: Vec<(f32, f32)> = (0..=480).map(|i| (HIGHWAY_X, i as f32 * 50.0 - TERRAIN_HALF_EXTENT)).collect();
    push_road(mesh, &highway, 7.0);
    // Each village to the highway, and the airfield's access road.
    for &((x, z), _) in &VILLAGES {
        push_road(mesh, &line((x, z), (HIGHWAY_X, z)), 4.0);
    }
    push_road(mesh, &line((180.0, -200.0), (HIGHWAY_X, -200.0)), 4.0);
}

fn line(a: (f32, f32), b: (f32, f32)) -> Vec<(f32, f32)> {
    let length = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
    let steps = (length / 40.0).ceil().max(1.0) as usize;
    (0..=steps)
        .map(|i| {
            let t = i as f32 / steps as f32;
            (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
        })
        .collect()
}

/// A road draped over the ground along `points`, `half` metres either side.
fn push_road(mesh: &mut Mesh, points: &[(f32, f32)], half: f32) {
    let at = |(x, z): (f32, f32)| Vec3::new(x, ground_height(x, z).max(LAKE_LEVEL + 0.3) + 0.35, z);
    for w in points.windows(2) {
        let (a, b) = (at(w[0]), at(w[1]));
        let side = (b - a).cross(Vec3::Y).normalize_or(Vec3::X) * half;
        mesh.quad(0, [a + side, a - side, b - side, b + side], ROAD);
    }
}

fn build_airfield(mesh: &mut Mesh) {
    let mut out = Vec::new();
    let pose = Pose::IDENTITY;
    // Mown strip, the parallel taxiway with its centreline, and links to the
    // runway at both ends and halfway.
    push_ground_rect(&mut out, pose, 26.0, 36.0, RUNWAY_FAR_Z + 15.0, RUNWAY_NEAR_Z - 15.0, 0.03, C_TAXIWAY);
    push_ground_rect(&mut out, pose, 30.8, 31.2, RUNWAY_FAR_Z + 25.0, RUNWAY_NEAR_Z - 25.0, 0.045, C_YELLOW);
    for z in [RUNWAY_NEAR_Z - 30.0, (RUNWAY_NEAR_Z + RUNWAY_FAR_Z) * 0.5, RUNWAY_FAR_Z + 30.0] {
        push_ground_rect(&mut out, pose, 14.0, 30.0, z - 9.0, z + 9.0, 0.025, C_TAXIWAY);
        push_ground_rect(&mut out, pose, 15.0, 31.0, z - 0.2, z + 0.2, 0.04, C_YELLOW);
    }
    build_world_runway(&mut out, pose);
    build_world_markings(&mut out, pose);
    build_world_side_objects(&mut out, pose);
    build_world_airport_landmarks(&mut out, pose);
    mesh.greybox(&out);
}
