use pbrt_r4::base::filter::{BoxFilter, Filter, GaussianFilter, TriangleFilter};
use pbrt_r4::film::film_base::{
    add_splat_packet_into_pixels, normalize_pixel, FilmBase, FilmBaseParameters,
};
use pbrt_r4::film::pixel_sensor::PixelSensor;
use pbrt_r4::film::splat_tile::{load_atomic_rgb, new_atomic_rgb_buffer};
use pbrt_r4::util::base::{Float, Point2i};
use pbrt_r4::util::geometry::{Bounds2i, Vector2};
use pbrt_r4::util::spectrum::{SampledSpectrum, SampledWavelengths};

type Vector2f = Vector2<f32>;

#[test]
fn sample_bounds_match_v4_filter_center_bounds() {
    let film = FilmBase::new(&FilmBaseParameters {
        full_resolution: Point2i::new(100, 80),
        pixel_bounds: Bounds2i::new(&Point2i::new(0, 0), &Point2i::new(100, 80)),
        filter: Filter::Gaussian(GaussianFilter::new(&Vector2f::new(1.5, 1.5), 0.5)),
        diagonal: 35.0,
        filename: "test.exr".to_string(),
        pixel_sensor: PixelSensor::default(),
        scale: 1.0,
        max_sample_luminance: Float::INFINITY,
    });

    assert_eq!(
        film.sample_bounds(),
        Bounds2i::new(&Point2i::new(-1, -1), &Point2i::new(101, 81))
    );
}

#[test]
fn normalize_pixel_preserves_negative_weighted_rgb() {
    let splat_pixel = [0.0, 0.0, 0.0];

    let c = normalize_pixel([-4.0, 6.0, -2.0], 2.0, &splat_pixel, 1.0, 1.0);

    assert_eq!(c, [-2.0, 3.0, -1.0]);
}

#[test]
fn normalize_pixel_preserves_negative_splats_after_scaling() {
    let splat_pixel = [-0.25, 0.5, -1.0];

    let c = normalize_pixel([1.0, -1.0, 0.0], 1.0, &splat_pixel, 1.0, 2.0);

    assert_eq!(c, [1.5, -1.0, -2.0]);
}

#[test]
fn normalize_pixel_applies_splat_scale_only_to_splats() {
    let splat_pixel = [8.0, 4.0, -2.0];

    let c = normalize_pixel([2.0, 4.0, 6.0], 2.0, &splat_pixel, 0.25, 2.0);

    assert_eq!(c, [6.0, 6.0, 5.0]);
}

#[test]
fn add_splat_packet_filters_footprint_and_clamps_sensor_rgb() {
    let bounds = Bounds2i::new(&Point2i::new(0, 0), &Point2i::new(4, 4));
    let splat_pixels = new_atomic_rgb_buffer(bounds.area() as usize);
    let sensor = PixelSensor::create("cie1931", 1.0, 100.0, 0.0).unwrap();
    let filter = Filter::Triangle(TriangleFilter::new(&Vector2f::new(1.0, 1.0)));
    let lambda = SampledWavelengths::sample_visible(0.37);
    let spectrum = SampledSpectrum::new(4.0);
    let sensor_rgb = sensor.to_sensor_rgb_from_packet(&spectrum, &lambda);
    let max_component = sensor_rgb[0].max(sensor_rgb[1]).max(sensor_rgb[2]);
    let max_sample_luminance = max_component * 0.5;

    add_splat_packet_into_pixels(
        &splat_pixels,
        bounds,
        &sensor,
        &filter,
        max_sample_luminance,
        &Vector2f::new(1.25, 1.25),
        &spectrum,
        &lambda,
    );

    assert!(splat_pixels
        .iter()
        .any(|pixel| load_atomic_rgb(pixel).iter().any(|value| *value != 0.0)));
    assert_eq!(load_atomic_rgb(&splat_pixels[2 * 4 + 2]), [0.0, 0.0, 0.0]);
}

#[test]
fn box_splat_does_not_deposit_into_conservative_bounds_neighbors() {
    let bounds = Bounds2i::new(&Point2i::new(0, 0), &Point2i::new(4, 4));
    let sensor = PixelSensor::create("cie1931", 1.0, 100.0, 0.0).unwrap();
    let filter = Filter::Box(BoxFilter::new(&Vector2f::new(0.5, 0.5)));
    let lambda = SampledWavelengths::sample_visible(0.37);
    let spectrum = SampledSpectrum::new(1.0);
    let expected = sensor.to_output_rgb_from_packet(&spectrum, &lambda);
    // Off-center positions in all four quadrants of the same pixel. The
    // conservative 2x2 splat bounds include centers outside the box support.
    for p in [
        Vector2f::new(1.25, 1.25),
        Vector2f::new(1.75, 1.25),
        Vector2f::new(1.25, 1.75),
        Vector2f::new(1.75, 1.75),
    ] {
        let splats = new_atomic_rgb_buffer(bounds.area() as usize);
        add_splat_packet_into_pixels(
            &splats,
            bounds,
            &sensor,
            &filter,
            Float::INFINITY,
            &p,
            &spectrum,
            &lambda,
        );
        for y in 0..4 {
            for x in 0..4 {
                let actual = load_atomic_rgb(&splats[y * 4 + x]);
                if (x, y) == (1, 1) {
                    assert_eq!(actual, expected);
                } else {
                    assert_eq!(
                        actual, [0.0; 3],
                        "unexpected splat at ({x}, {y}) from {p:?}"
                    );
                }
            }
        }
    }
}
