from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


_TRAINING_EXAMPLES = {
    "Garbage and Sanitation": [
        "garbage is piling up outside the market",
        "the trash bins have not been emptied",
        "there is litter and rubbish all over the park",
        "people are dumping waste on the roadside",
        "kachra has been lying in the street for days",
        "kooda aur gandagi jama ho rahi hai",
        "कूड़ेदान भरा हुआ है और कचरा सड़क पर पड़ा है",
        "पार्क में गंदगी है और सफाई नहीं हुई",
        "कचरा गाड़ी कई दिनों से नहीं आई",
        "dustbin overflowed near our apartment",
    ],
    "Roads and Potholes": [
        "a large pothole has damaged the road",
        "the road is broken near the school",
        "there are several dangerous holes in the street",
        "the pavement has cracked and needs repair",
        "sadak par bada gaddha ho gaya hai",
        "rasta toot gaya hai aur chalna mushkil hai",
        "सड़क पर गहरा गड्ढा है",
        "हमारी गली की सड़क टूट गई है",
        "road surface is badly damaged after the rain",
        "the broken road is causing traffic problems",
    ],
    "Streetlights and Electricity": [
        "the street light has stopped working",
        "there is no electricity in our neighborhood",
        "a power pole is sparking near the houses",
        "the street lamp has been dark for a week",
        "bijli nahi aa rahi hai in our lane",
        "light band hai aur khamba se taar latak raha hai",
        "स्ट्रीट लाइट कई दिनों से बंद है",
        "बिजली का खंभा गिरने वाला है और तार लटक रहे हैं",
        "transformer is making sparks and the power is out",
        "electricity supply keeps going off in our area",
    ],
    "Water Leakage": [
        "water is leaking from a broken pipe",
        "a burst water pipe is flooding the road",
        "the public tap has been leaking all day",
        "there is no water supply in the neighborhood",
        "paani ki pipe toot gayi hai",
        "nal se paani leak ho raha hai",
        "पानी की पाइप में रिसाव हो रहा है",
        "टूटी हुई पाइप से पानी सड़क पर बह रहा है",
        "the water line is leaking outside our building",
        "no water is coming from the supply line",
    ],
    "Drainage and Flooding": [
        "the storm drain is blocked with mud",
        "sewage is overflowing from the drain",
        "waterlogging has flooded the street",
        "the open gutter is clogged and smells bad",
        "naali jam ho gayi hai aur paani bhar raha hai",
        "baarish ka paani gali mein jama hai",
        "नाली जाम है और पानी सड़क पर भर गया है",
        "बारिश के बाद इलाके में जलभराव हो गया",
        "the sewer is overflowing near the houses",
        "drainage water is flooding the road",
    ],
    "Other Public Issue": [
        "a broken public bench needs repair",
        "there is a fallen tree blocking the footpath",
        "the public park gate is damaged",
        "please repair the community hall roof",
        "stray dogs are creating a problem near the school",
        "footpath par bada ped gir gaya hai",
        "सार्वजनिक पार्क का झूला टूट गया है",
        "फुटपाथ पर पेड़ गिरा हुआ है",
        "the bus stop shelter has been vandalized",
        "a public signboard is missing from the crossing",
    ],
}

_CONFIDENCE_THRESHOLD = 0.25


@lru_cache(maxsize=1)
def _get_model():
    texts = []
    labels = []
    for category, examples in _TRAINING_EXAMPLES.items():
        texts.extend(examples)
        labels.extend([category] * len(examples))

    model = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "words",
                            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                        ),
                        (
                            "characters",
                            TfidfVectorizer(
                                analyzer="char",
                                ngram_range=(2, 5),
                                min_df=1,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=0),
            ),
        ]
    )
    return model.fit(texts, labels)


def predict_category(description):
    """Return the model's best category and its probability estimate."""
    model = _get_model()
    probabilities = model.predict_proba([description])[0]
    best_index = probabilities.argmax()
    category = model.classes_[best_index]
    return str(category), float(probabilities[best_index])


def confidence_threshold():
    return _CONFIDENCE_THRESHOLD


def classify_with_fallback(description, fallback_classifier):
    category, confidence = predict_category(description)
    if confidence < confidence_threshold():
        return fallback_classifier(description), confidence, "keyword fallback"
    return category, confidence, "ML model"
