use super::material_eval_context::MaterialEvalContext;
use crate::bxdfs::DiffuseBxDF;
use crate::paramdict::*;
use crate::textures::*;
use crate::util::base::*;
use crate::util::error::*;
use crate::util::spectrum::*;
use std::sync::Arc;

pub struct EmissiveMaterial {
    l: Arc<SpectrumTexture>,
    scale: Float,
    two_sided: bool,
}

impl EmissiveMaterial {
    pub fn get_bxdf(&self) -> DiffuseBxDF {
        DiffuseBxDF::new(SampledSpectrum::zero())
    }

    pub fn le<E: TextureEvaluator>(
        &self,
        tex_eval: &E,
        ctx: &MaterialEvalContext,
        n: &Normal3f,
        w: &Vector3f,
        lambda: &SampledWavelengths,
    ) -> SampledSpectrum {
        if !self.two_sided && Vector3f::dot(n, w) < 0.0 {
            return SampledSpectrum::zero();
        }
        tex_eval.evaluate_spectrum(self.l.as_ref(), ctx.texture_context(), lambda) * self.scale
    }

    pub fn create(mp: &TextureParameterDictionary) -> Result<EmissiveMaterial, PbrtError> {
        let color_space = mp.params.color_space();
        let illuminant = Spectrum::from(color_space.illuminant.to_dense());
        let l_texture = mp.get_spectrum_texture_or_null_typed("L", SpectrumType::Illuminant)?;
        let l_constant = if mp.has_texture_name("L") || l_texture.is_none() {
            None
        } else {
            Some(mp.get_one_spectrum_typed("L", &illuminant, SpectrumType::Illuminant))
        };
        let photometric = spectrum_to_photometric(l_constant.as_ref().unwrap_or(&illuminant));
        let scale =
            mp.get_one_float("scale", 1.0) / if photometric > 0.0 { photometric } else { 1.0 };
        let two_sided = mp.get_one_bool("twosided", false);

        let l = l_texture.unwrap_or_else(|| {
            Arc::new(SpectrumTexture::Constant(ConstantTexture::new(&illuminant)))
        });
        Ok(EmissiveMaterial {
            l,
            scale,
            two_sided,
        })
    }
}
