let enginePromise;

export async function generate(text) {
  if (!enginePromise) {
    enginePromise = import(
      'https://cdn.jsdelivr.net/npm/@mintplex-labs/piper-tts-web@1.0.5/+esm'
    ).catch(error => {
      enginePromise = null;
      throw error;
    });
  }

  const tts = await enginePromise;

  return await tts.predict({
    text: text,
    voiceId: 'pl_PL-mc_speech-medium'
  });
}
