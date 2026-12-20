#![cfg(feature = "denoise-burn")]

use pbrt_r4::util::tza::{parse_tza, TzaTensor};

struct Entry<'a> {
    name: &'a str,
    dims: &'a [u32],
    layout: &'a str,
    dtype: u8,
    data: Vec<u8>,
}

fn build(entries: &[Entry]) -> Vec<u8> {
    let mut bytes = vec![0xD7, 0x41, 2, 0];
    bytes.extend_from_slice(&[0; 8]);
    let mut offsets = Vec::new();
    for entry in entries {
        offsets.push(bytes.len() as u64);
        bytes.extend_from_slice(&entry.data);
    }
    let table = bytes.len() as u64;
    bytes[4..12].copy_from_slice(&table.to_le_bytes());
    bytes.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (entry, offset) in entries.iter().zip(offsets) {
        bytes.extend_from_slice(&(entry.name.len() as u16).to_le_bytes());
        bytes.extend_from_slice(entry.name.as_bytes());
        bytes.push(entry.dims.len() as u8);
        for dim in entry.dims {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
        bytes.extend_from_slice(entry.layout.as_bytes());
        bytes.push(entry.dtype);
        bytes.extend_from_slice(&offset.to_le_bytes());
    }
    bytes
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect()
}

fn sample() -> Vec<u8> {
    build(&[
        Entry {
            name: "enc_conv0.weight",
            dims: &[2, 1, 1, 1],
            layout: "oihw",
            dtype: b'h',
            data: f16_bytes(&[0.5, -2.0]),
        },
        Entry {
            name: "enc_conv0.bias",
            dims: &[2],
            layout: "x",
            dtype: b'f',
            data: [1.25f32, 3.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        },
    ])
}

#[test]
fn parses_f16_and_f32_tensors() {
    let tensors = parse_tza(&sample()).unwrap();
    assert_eq!(tensors.len(), 2);
    assert_eq!(
        tensors["enc_conv0.weight"],
        TzaTensor {
            dims: vec![2, 1, 1, 1],
            layout: "oihw".to_string(),
            data: vec![0.5, -2.0],
        }
    );
    assert_eq!(tensors["enc_conv0.bias"].data, vec![1.25, 3.0]);
}

#[test]
fn rejects_bad_magic_and_version() {
    let mut bytes = sample();
    bytes[0] = 0;
    assert!(parse_tza(&bytes).is_err());
    let mut bytes = sample();
    bytes[2] = 1;
    assert!(parse_tza(&bytes).is_err());
}

#[test]
fn rejects_truncated_files() {
    let bytes = sample();
    for len in [0, 3, 11, bytes.len() - 1] {
        assert!(parse_tza(&bytes[..len]).is_err(), "length {len}");
    }
}

#[test]
fn rejects_data_out_of_range_and_bad_fields() {
    let mut entry = Entry {
        name: "w",
        dims: &[1 << 20],
        layout: "x",
        dtype: b'f',
        data: vec![0; 8],
    };
    assert!(parse_tza(&build(&[entry])).is_err());
    entry = Entry {
        name: "w",
        dims: &[1],
        layout: "x",
        dtype: b'd',
        data: vec![0; 8],
    };
    assert!(parse_tza(&build(&[entry])).is_err());
    entry = Entry {
        name: "w",
        dims: &[1],
        layout: "y",
        dtype: b'f',
        data: vec![0; 4],
    };
    assert!(parse_tza(&build(&[entry])).is_err());
}

#[test]
#[ignore = "needs PBRT_R4_TZA pointing at an OIDN weights file such as rt_hdr_alb_nrm.tza"]
fn reads_oidn_weights() {
    let path = std::env::var("PBRT_R4_TZA").unwrap();
    let tensors = pbrt_r4::util::tza::read_tza(path.as_ref()).unwrap();
    assert_eq!(tensors["enc_conv0.weight"].dims, vec![32, 9, 3, 3]);
    assert_eq!(tensors["dec_conv0.weight"].dims, vec![3, 32, 3, 3]);
    assert_eq!(tensors["dec_conv0.bias"].dims, vec![3]);
}

#[test]
fn rejects_shared_payloads_and_duplicate_names() {
    let mut bytes = build(&[Entry {
        name: "w",
        dims: &[64],
        layout: "x",
        dtype: b'f',
        data: vec![0; 256],
    }]);
    let table = u64::from_le_bytes(bytes[4..12].try_into().unwrap()) as usize;
    let record = bytes[table + 4..].to_vec();
    let count = 4u32;
    bytes.truncate(table);
    bytes.extend_from_slice(&count.to_le_bytes());
    for i in 0..count {
        let mut entry = record.clone();
        entry[2] = b'a' + i as u8;
        bytes.extend_from_slice(&entry);
    }
    let error = parse_tza(&bytes).unwrap_err().to_string();
    assert!(error.contains("exceed"), "{error}");

    let duplicate = Entry {
        name: "w",
        dims: &[1],
        layout: "x",
        dtype: b'f',
        data: vec![0; 4],
    };
    let again = Entry {
        data: vec![0; 4],
        ..duplicate
    };
    let error = parse_tza(&build(&[duplicate, again]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("Duplicate"), "{error}");
}
