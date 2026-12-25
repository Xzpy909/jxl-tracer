//! Converts the first frame of a JPEG XL file to a PAM file with 8 bits per sample.

use std::error::Error;
use std::io::Write;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, input, output] = &args[..] else {
        return Err("usage: jxl2pam input.jxl output.pam".into());
    };
    let data = std::fs::read(input)?;
    let mut decoder = jxl_tracer::Decoder::new(&data)?;
    let frame = decoder.next_frame()?.ok_or("the file has no frames")?;
    let mut out = std::fs::File::create(output)?;
    write!(
        out,
        "P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n",
        frame.width, frame.height
    )?;
    out.write_all(&frame.to_rgba8())?;
    Ok(())
}
