//! What a music model's card says it takes and what its stream tells of a song, held against the songs themselves: each
//! music model's engine test calls these on its tiny checkpoint.

use base64::{Engine as _, prelude::BASE64_STANDARD};
use futures::StreamExt;
use inference::{
    Model, MusicCapabilities, MusicGenerationRequest, MusicScoreMode, MusicWithDetails,
};
use inference_api::{api_error::ApiErrorKind, speech_streams::SpeechStream};
use serde_json::Value;

const SCORE: &str = "K:C\nCDEF|";

pub fn capabilities(model: &Model) -> anyhow::Result<MusicCapabilities> {
    let mut cards = model.models()?.data.into_iter();
    let takes = cards.find_map(|card| card.music);
    takes.ok_or_else(|| anyhow::anyhow!("no card says what the model takes"))
}

async fn next(song: &mut SpeechStream) -> anyhow::Result<Value> {
    let event = song.events.next().await;
    let event = event.ok_or_else(|| anyhow::anyhow!("the stream ended early"))?;
    Ok(serde_json::from_str(&event)?)
}

/// A song under way, read until it is being rendered.
pub async fn rendering(
    model: &Model,
    request: &MusicGenerationRequest,
) -> anyhow::Result<SpeechStream> {
    let body = serde_json::to_vec(request)?;
    let mut song = model.music_generation_stream_json(&body).await?;
    loop {
        let event = next(&mut song).await?;
        assert_eq!(event["event"], "progress", "{event}");
        if event["data"]["stage"] == "rendering" {
            return Ok(song);
        }
    }
}

/// Its last event, what is left of the others being progress.
pub async fn last(song: &mut SpeechStream) -> anyhow::Result<Value> {
    loop {
        let event = next(song).await?;
        if event["event"] != "progress" {
            assert!(song.events.next().await.is_none(), "after {event}");
            return Ok(event);
        }
    }
}

/// Streams a song of `seconds`: it is written, then rendered to the last step, and is then the song of a plain request.
pub async fn tells_how_far(
    model: &Model,
    request: &MusicGenerationRequest,
    seconds: f64,
) -> anyhow::Result<()> {
    let body = serde_json::to_vec(request)?;
    let mut stream = model.music_generation_stream_json(&body).await?;
    let (mut written, mut rendered) = (Vec::new(), Vec::new());
    let song = loop {
        let event = next(&mut stream).await?;
        let data = &event["data"];
        match (event["event"].as_str(), data["stage"].as_str()) {
            (Some("progress"), Some("writing")) => {
                assert!(rendered.is_empty(), "written after it was rendered");
                written.extend(data["seconds_written"].as_f64());
            }
            (Some("progress"), Some("rendering")) => {
                rendered.push((data["done"].as_u64(), data["total"].as_u64()));
            }
            (Some("done"), _) => break event["data"].clone(),
            _ => anyhow::bail!("{event}"),
        }
    };
    assert!(stream.events.next().await.is_none());
    assert_eq!(written, [0.0, seconds]);
    let total = rendered[0].1.expect("a total");
    assert!(total > 1, "{total} steps");
    let every = (0..=total).map(|done| (Some(done), Some(total)));
    assert_eq!(rendered, every.collect::<Vec<_>>());
    let song: MusicWithDetails = serde_json::from_value(song)?;
    let plain = model.generate_music(request.clone()).await?;
    assert_eq!(BASE64_STANDARD.decode(song.audio)?, plain.bytes);
    Ok(())
}

/// Asks `model` for everything its card reports; `plain` is a short song by the options every model has.
pub async fn keeps_its_word(
    model: &Model,
    plain: MusicGenerationRequest,
) -> anyhow::Result<MusicCapabilities> {
    let takes = capabilities(model)?;
    let scored = !takes.score_modes.is_empty();
    let plain = MusicGenerationRequest {
        guidance_scale: None,
        score_mode: None,
        // the tiny models read no more than a short one
        score: scored.then(|| SCORE.to_string()),
        ..plain
    };
    let sung = async |what: &str, request: MusicGenerationRequest| {
        let song = model.music_generation(request).await;
        let song = song.map_err(|err| anyhow::anyhow!("{what}: {err}"))?;
        anyhow::ensure!(!song.bytes.is_empty(), "{what}: no audio");
        anyhow::Ok(song.bytes)
    };
    let refused = async |what: &str, request: MusicGenerationRequest| {
        let song = model.music_generation(request).await;
        let err = song.err();
        let err = err.ok_or_else(|| anyhow::anyhow!("{what} was not refused"))?;
        anyhow::ensure!(err.kind == ApiErrorKind::InvalidRequest, "{what}: {err}");
        anyhow::Ok(err.to_string())
    };
    let with = |change: &dyn Fn(&mut MusicGenerationRequest)| {
        let mut request = plain.clone();
        change(&mut request);
        request
    };
    let song = sung("a plain song", plain.clone()).await?;

    let wordless = with(&|r| r.lyrics = Some(String::new()));
    match takes.empty_lyrics {
        true => drop(sung("empty lyrics", wordless).await?),
        false => drop(refused("empty lyrics", wordless).await?),
    }
    refused("no lyrics", with(&|r| r.lyrics = None)).await?;

    let longer = with(&|r| r.max_duration = Some(takes.max_duration + 1.0));
    let longer = refused("a longer song", longer).await?;
    anyhow::ensure!(
        longer.contains(&format!("{}", takes.max_duration)),
        "{longer}"
    );

    let guided = with(&|r| r.guidance_scale = Some(takes.guidance_scale));
    assert_eq!(sung("the default guidance", guided).await?, song);
    let guided = with(&|r| r.guidance_scale = Some(takes.guidance_scale + 2.0));
    assert_ne!(sung("another guidance", guided).await?, song);
    let unset = sung("default steps", with(&|r| r.steps = None)).await?;
    let steps = with(&|r| r.steps = Some(takes.steps));
    assert_eq!(sung("the default steps", steps).await?, unset);
    assert_ne!(unset, song, "`plain` is to ask for other steps");

    for mode in [
        MusicScoreMode::Full,
        MusicScoreMode::Melody,
        MusicScoreMode::Off,
    ] {
        let what = format!("score mode {mode:?}");
        let asked = with(&|r| {
            r.score_mode = Some(mode);
            r.score = r.score.take().filter(|_| mode != MusicScoreMode::Off);
        });
        if takes.score_modes.contains(&mode) {
            let same = sung(&what, asked).await? == song;
            assert_eq!(same, takes.score_modes[0] == mode, "{what}");
        } else {
            refused(&what, asked).await?;
        }
    }
    if !scored {
        let score = with(&|r| r.score = Some(SCORE.to_string()));
        refused("a score", score).await?;
    }
    Ok(takes)
}
