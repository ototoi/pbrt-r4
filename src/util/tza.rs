//! Reader for Open Image Denoise weight files (`.tza`), following
//! `core/tza.cpp` in OIDN.
//!
//! Layout (little-endian):
//!
//! ```text
//! 0: u16 magic 0x41D7, u8 major (2), u8 minor
//! 4: u64 table offset
//! table: u32 n_tensors, then for each tensor:
//!     u16 name_length, name bytes
//!     u8  ndims, ndims * u32 dims
//!     ndims bytes layout ("x" or "oihw")
//!     u8  dtype ('f' = f32, 'h' = f16)
//!     u64 data offset
//! ```

use crate::util::error::PbrtError;

use std::collections::HashMap;
use std::path::Path;

const MAGIC: u16 = 0x41D7;

#[derive(Debug, Clone, PartialEq)]
pub struct TzaTensor {
    pub dims: Vec<usize>,
    pub layout: String,
    pub data: Vec<f32>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], PbrtError> {
        let end = self
            .offset
            .checked_add(len)
            .filter(|&end| end <= self.bytes.len())
            .ok_or_else(|| PbrtError::error("Truncated tza file."))?;
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, PbrtError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, PbrtError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, PbrtError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<usize, PbrtError> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            .map_err(|_| PbrtError::error("Invalid tza offset."))
    }
}

pub fn parse_tza(bytes: &[u8]) -> Result<HashMap<String, TzaTensor>, PbrtError> {
    let mut header = Cursor { bytes, offset: 0 };
    if header.u16()? != MAGIC {
        return Err(PbrtError::error("Invalid tza magic."));
    }
    let major = header.u8()?;
    if major != 2 {
        return Err(PbrtError::error(&format!(
            "Unsupported tza version {major}."
        )));
    }
    header.u8()?;
    let mut table = Cursor {
        bytes,
        offset: header.u64()?,
    };
    let count = table.u32()?;
    let mut tensors = HashMap::new();
    let mut total_size = 0usize;
    for _ in 0..count {
        let name_length = table.u16()? as usize;
        let name = std::str::from_utf8(table.take(name_length)?)
            .map_err(|_| PbrtError::error("Invalid tza tensor name."))?
            .to_string();
        let ndims = table.u8()? as usize;
        let mut dims = Vec::with_capacity(ndims);
        for _ in 0..ndims {
            let dim = table.u32()?;
            if dim == 0 || dim > 1 << 30 {
                return Err(PbrtError::error(&format!(
                    "Invalid dimension in tza tensor \"{name}\"."
                )));
            }
            dims.push(dim as usize);
        }
        let layout = std::str::from_utf8(table.take(ndims)?)
            .ok()
            .filter(|layout| matches!(*layout, "x" | "oihw"))
            .ok_or_else(|| PbrtError::error(&format!("Invalid layout in tza tensor \"{name}\".")))?
            .to_string();
        let dtype = table.u8()?;
        let mut data = Cursor {
            bytes,
            offset: table.u64()?,
        };
        let element_size = match dtype {
            b'f' => 4,
            b'h' => 2,
            _ => {
                return Err(PbrtError::error(&format!(
                    "Invalid data type in tza tensor \"{name}\"."
                )));
            }
        };
        let size = dims
            .iter()
            .try_fold(element_size, |acc: usize, &dim| acc.checked_mul(dim))
            .ok_or_else(|| PbrtError::error("Invalid tza tensor size."))?;
        // Tensors in a valid file do not overlap, so their data fits in the file.
        total_size = total_size
            .checked_add(size)
            .filter(|&total| total <= bytes.len())
            .ok_or_else(|| PbrtError::error("Tza tensors exceed the file size."))?;
        if tensors.contains_key(&name) {
            return Err(PbrtError::error(&format!(
                "Duplicate tza tensor \"{name}\"."
            )));
        }
        let raw = data.take(size)?.chunks_exact(element_size);
        let values = if dtype == b'f' {
            raw.map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        } else {
            raw.map(|b| half::f16::from_le_bytes(b.try_into().unwrap()).to_f32())
                .collect()
        };
        tensors.insert(
            name,
            TzaTensor {
                dims,
                layout,
                data: values,
            },
        );
    }
    Ok(tensors)
}

pub fn read_tza(path: &Path) -> Result<HashMap<String, TzaTensor>, PbrtError> {
    let bytes =
        std::fs::read(path).map_err(|e| PbrtError::error(&e.to_string()).with_file(path))?;
    parse_tza(&bytes).map_err(|e| e.with_file(path))
}
