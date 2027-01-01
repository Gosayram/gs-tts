# Альтернативные русские TTS-движки и модели

Сводка по экосистеме (источник: alphacep/awesome-russian-speech и репозитории проектов):
что умеют, что говорит лицензия и чем полезны нашему конвейеру.

| Проект | Что это | Лицензия | Для нас |
|---|---|---|---|
| tiny-voca-ru (наш базовый) | 4,5M параметров, ONNX, фронтенд с ударениями и омографами | OpenRAIL (модель); код — в `base/LICENSE` | основной путь |
| [vosk-tts](https://github.com/alphacep/vosk-tts) | офлайн-синтез Vosk/Kaldi: `pip install vosk-tts`, модель `vosk-model-tts-ru-0.9-multi` — 5 русских голосов (ID 0–4) | код Apache-2.0; условия модели — на alphacephei.com/vosk/models | запасной движок инференса, быстрый на CPU |
| [sova-tts](https://github.com/sovaai/sova-tts) | VITS/HIFI-сервис в docker (ветка v1.1) | код Apache-2.0; датасет SOVA-TTS лицензии не заявляет | референс сервиса; датасет в реестре заблокирован |
| [TeraTTS](https://github.com/Tera2Space/TeraTTS) | `pip install TeraTTS`, Glow-TTS + HiFi-GAN, голоса на HF Tera2Space | код — LICENSE.txt; лицензии моделей — на карточках HF | готовые альтернативные голоса |
| XTTS-v2 | клонирование голоса по ~6 с референса; поддерживаемый форк — [idiap/coqui-ai-TTS](https://github.com/idiap/coqui-ai-TTS) (репозиторий Jaden-J удалён с GitHub) | CPML — **некоммерческая** | только эксперименты, не для приложения |
| [omogr/xtts-ru-ipa](https://huggingface.co/omogr/xtts-ru-ipa) | ru-дообучение XTTS с IPA | CC-BY-NC-SA — заблокировано | не используем |
| [tiny-vanya](https://huggingface.co/region23/tiny-vanya) («Малёк Ванёк») | компактный локальный синтез ru/en, ONNX и Core ML | OpenRAIL | вариант для iOS/macOS без своего обучения |
| [RHVoice](https://github.com/RHVoice) | формантный синтез, очень быстрый | LGPL | качество ниже нейросетей |
| [bene-ges/tts_ru_hifigan_ruslan](https://huggingface.co/bene-ges/tts_ru_hifigan_ruslan) | HiFi-GAN вокодер под RUSLAN | CC-BY-NC — заблокировано | не используем |

## Выводы для конвейера

- **Данные**: реестр пополнился ToneBooks, ToneWebinars и ESpeech-webinars (Apache-2.0,
  суммарно тысячи часов); первые два — parquet (нужна конвертация в `metadata.csv`),
  ESpeech — tar-архив ~70 ГБ частями, вручную.
- **Клонирование голоса**: разрешённой для коммерции модели в экосистеме сейчас нет —
  XTTS-v2 (CPML) и его ru-дообучения все NC. Путь клонирования — только вне приложения.
- **Инференс**: запасной CPU-движок — vosk-tts; компактный вариант для iOS/macOS —
  tiny-vanya (OpenRAIL).
