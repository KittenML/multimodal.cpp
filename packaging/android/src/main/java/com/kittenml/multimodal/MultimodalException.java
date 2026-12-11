package com.kittenml.multimodal;

/** A failed Multimodal.cpp call or request (status code, public error code and message from the C ABI). */
public class MultimodalException extends RuntimeException {
  public MultimodalException(String message) { super(message); }
}
