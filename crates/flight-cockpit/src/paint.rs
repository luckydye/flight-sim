//! What the tiles are drawn with besides their own pictures: made or unpacked
//! without the GPU by whoever builds the tiles (see `builders`), one by one.
//! Until it is there they go without what it is for.
use crate::facades::Cover;
use crate::streets;
use cheet_renderer::Material;
use crate::world::TREE_NEAR;
use flight_core::scenery::SPECIES;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Paint {
    /// One of the pictures of streets.
    Street(usize),
    /// The maps of one of `Cover::ALL`.
    Facade(usize),
    /// The atlases of one of `SPECIES` as seen from afar.
    Impostor(usize),
}

impl Paint {
    /// All of it: first what is made of nothing, then what is large, in the order
    /// of how much of the world it shows on.
    pub fn all() -> impl Iterator<Item = Self> {
        (0..streets::PICTURES).map(Self::Street).chain((0..Cover::ALL.len()).map(Self::Facade)).chain((0..SPECIES.len()).map(Self::Impostor))
    }

    /// The file it is unpacked from, if it is from one: large, and only for this.
    pub fn file(self) -> Option<PathBuf> {
        match self {
            Self::Street(_) | Self::Facade(_) => None,
            Self::Impostor(species) => Some(Path::new("assets/trees").join(format!("{}-impostor.cheetmesh", SPECIES[species]))),
        }
    }

    /// The pixels of its maps, by what its `file` holds.
    pub fn make(self, file: Option<Vec<u8>>) -> Result<Vec<Vec<u8>>, String> {
        match (self, file) {
            (Self::Street(i), None) => Ok(vec![streets::picture_of(i)]),
            (Self::Facade(i), None) => Ok(Cover::ALL[i].maps()),
            (Self::Impostor(species), Some(file)) => {
                let name = SPECIES[species];
                let mesh = cheet_scene::cheetmesh::decode(&file, &mut |name| Err(format!("no library {name}")))?;
                let material = &mesh.materials[0];
                if (Material { impostor_near: TREE_NEAR, ..material.material.clone() }) != impostor() || material.textures() != [0, 1, -1, 2, -1] {
                    return Err(format!("{name}-impostor.cheetmesh: not the material impostors are drawn with"));
                }
                Ok(mesh.textures.iter().map(|texture| texture.pixels.to_vec()).collect())
            }
            (paint, _) => Err(format!("{paint:?} is made from its file, or from none")),
        }
    }
}

/// What tools/build_trees.py makes the impostors of, without their maps.
pub(crate) fn impostor() -> Material<'static> {
    Material {
        roughness: 0.9,
        transmission: [0.55, 0.65, 0.25],
        transmission_strength: 0.06,
        cuticle_roughness: 0.35,
        impostor: 12,
        impostor_near: TREE_NEAR,
        ..Default::default()
    }
}
