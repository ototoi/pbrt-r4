use std::str::FromStr;

/// `--gpu-tile-size`: a square tile side in pixels, or `auto` (also `0`) for
/// tiles as large as the wavefront memory budget allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuTileSize {
    Square(u32),
    Auto,
}

impl FromStr for GpuTileSize {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        match value.parse::<u32>() {
            Ok(0) => Ok(Self::Auto),
            Ok(size) => Ok(Self::Square(size)),
            Err(_) => Err(format!(
                "expected a number of pixels or `auto`, got `{value}`"
            )),
        }
    }
}
