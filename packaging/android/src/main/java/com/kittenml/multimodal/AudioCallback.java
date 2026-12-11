package com.kittenml.multimodal;

/** Receives PCM chunks (s16le mono at Model.sampleRate()). Return false to cancel the request. */
public interface AudioCallback {
  boolean onAudio(byte[] pcm);
}
