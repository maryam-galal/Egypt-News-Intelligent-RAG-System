"""Regression tests for the real-chatbot failure audit (cases A-I).

Deterministic fixtures only: no network, no database, no LLM. Each negative
test mirrors a reported live failure; paired positive tests prove legitimate
evidence is not rejected.
"""
import unittest
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from src.arabic_query import classify_news_domain, is_broad_domain_request
from src.query_router import resolve_conversational_followup, route_query_fast_path
from src.rag_engine import _build_domain_overview_answer, _item_finance_focus, _item_matches_domain
from src.rag_evidence_assessment import assess_evidence


def _np(title, summary, date="2026-12-09", **kw):
    item = dict(
        source_type="newspaper", title=title, summary_generated=summary,
        chunks=[summary], published_at=date, source_name="مصدر",
    )
    item.update(kw)
    return item


class TestCaseAIdentityPerson(unittest.TestCase):
    def test_headline_subject_article_is_usable(self):
        item = _np(
            "بعد نجاحها في الثانوية.. سوزي الأردنية تعلن خطبتها قريبا",
            "أعلنت سوزي الأردنية خطبتها قريبا بعد نجاحها في الثانوية العامة وحصولها على 205 درجات.",
        )
        self.assertTrue(assess_evidence("من هى سوزي الأردنية", [item]).sufficient)


class TestCaseBMetro(unittest.TestCase):
    def test_traffic_landmark_mention_cannot_answer_metro_question(self):
        traffic = _np(
            "حالة المرور في القاهرة والجيزة اليوم",
            "شهدت شوارع القاهرة والجيزة ازدحاما مروريا كبيرا اليوم أمام محطة مترو الأنفاق بسبب كثافة السيارات.",
        )
        result = assess_evidence("هل يوجد مترو فى القاهرة؟", [traffic])
        self.assertFalse(result.sufficient)

    def test_real_metro_history_article_is_usable(self):
        metro = _np(
            "مترو الأنفاق.. تاريخ أول خط في القاهرة عام 1987",
            "بدأ تشغيل مترو الأنفاق في القاهرة عام 1987 ويعمل به خطوط رئيسية تخدم ملايين الركاب يوميا.",
        )
        self.assertTrue(assess_evidence("هل يوجد مترو فى القاهرة؟", [metro]).sufficient)

    def test_structured_details_chunk_landmark_mention_rejected(self):
        # Live pattern: a traffic article whose details chunk mentions
        # "أعمال إنشاء محطات مترو الأنفاق" only as the cause of congestion.
        item = _np(
            "تعرف على الحالة المرورية بشوارع وميادين ومحاور القاهرة والجيزة היום الأحد",
            "شهدت الطرق الرئيسية في القاهرة والجيزة انتظاماً في حركة السيارات مع وجود بعض الكثافات.",
        )
        item["chunks"] = [
            item["summary_generated"],
            "المشكلات المرصودة: أخرى (متوسط): بعض الكثافات والتباطؤ المروري بسبب أعمال إنشاء محطات مترو الأنفاق.",
        ]
        self.assertFalse(assess_evidence("هل يوجد مترو فى القاهرة؟", [item]).sufficient)


class TestCaseCWeather(unittest.TestCase):
    def test_metadata_only_item_cannot_answer_weather(self):
        item = _np(
            "بيان الأرصاد الجوية",
            "[المصدر: صدى البلد | القسم: أخرى | التاريخ: 2026-12-09 | الكيانات: الهيئة العامة للأرصاد الجوية، مصر]",
            category="أخرى",
        )
        self.assertFalse(assess_evidence("ما توقعات الطقس", [item]).sufficient)

    def test_real_forecast_is_usable(self):
        item = _np(
            "الأرصاد تعلن توقعات طقس اليوم",
            "توقعت الهيئة العامة للأرصاد الجوية طقسا حارا اليوم مع درجات حرارة تصل إلى 32 درجة مئوية ونشاط للرياح على السواحل.",
        )
        self.assertTrue(assess_evidence(
            "ما توقعات الطقس", [item],
            now=datetime(2026, 12, 10, 12, tzinfo=ZoneInfo("Africa/Cairo")),
        ).sufficient)


class TestCaseDForeignAffairsAndWhoIs(unittest.TestCase):
    def test_foreign_affairs_is_broad_politics_overview(self):
        q = "كيف هى الاحوال الخارجيه للبلاد"
        self.assertEqual(classify_news_domain(q), "politics")
        self.assertTrue(is_broad_domain_request(q))

    def test_passing_mention_cannot_identify_person(self):
        text = (
            "تحدث الناقد الأدبي في ندوة بمعرض القاهرة الدولي للكتاب عن دور الثقافة في المجتمع المصري "
            "وأهمية القراءة للشباب، ثم أشار في سياق حديثه عن العلماء العرب إلى مساهمة الدكتور مجدي يعقوب في نشر الثقافة العلمية "
            "بين الطلاب، وتناولت الندوة أيضا تاريخ المعرض وأبرز الفعاليات الثقافية."
        )
        item = _np("ناقد أدبي: معرض الكتاب يعزز الثقافة في المجتمع", text)
        self.assertFalse(assess_evidence("من هو مجدي يعقوب", [item]).sufficient)

    def test_hossam_hassan_in_incidental_lawyer_transcript_cannot_identify_person(self):
        item = {
            "source_type": "youtube",
            "title": "ناصر يكشف كواليس قضية مرتضى منصور ودان طليقة حسام حسن",
            "summary_generated": "محامٍ يتحدث عن مرافعته في قضية مرتضى منصور، ويذكر طليقة حسام حسن عرضًا.",
            "chunks": ["المتحدث محامٍ في قضية مرتضى منصور، مع ذكر طليقة حسام حسن ضمن سياق جانبي."],
            "published_at": "2026-12-03 22:30",
        }
        self.assertFalse(assess_evidence("من هو حسام حسن؟", [item]).sufficient)

    def test_descriptive_article_identifies_person(self):
        item = _np(
            "الدكتور مجدي يعقوب يشرح أحدث جراحات القلب",
            "الدكتور مجدي يعقوب هو جراح القلب المصري الشهير ومؤسس مركز القلب في أسوان.",
        )
        self.assertTrue(assess_evidence("من هو مجدي يعقوب", [item]).sufficient)

    def test_bookfair_title_mention_cannot_identify_person(self):
        # Live pattern: headline puts the name after another person's name and
        # credits a contribution to the fair; the body is about the critic.
        item = _np(
            "حسين حمودة: مجدي يعقوب أسهم في الثقافة العلمية واختياره لشخصية المعرض مستحق",
            "د. حسين حمودة، الناقد الأدبي، يشيد بمعرض القاهرة الدولي للكتاب ويأمل في تحقيق المزيد من النجاح للدورة المقبلة، مع تأكيد على أهمية مشاركة مجدي يعقوب في الثقافة العلمية.",
        )
        self.assertFalse(assess_evidence("من هو مجدي يعقوب", [item]).sufficient)


class TestCaseFUnemployment(unittest.TestCase):
    def test_job_vacancies_cannot_answer_national_rate(self):
        item = _np(
            "7717 فرصة عمل بالشرقية",
            "أعلنت مديرية القوى العاملة بالشرقية توفير 7717 فرصة عمل للشباب في شركات القطاع الخاص بالمحافظة.",
        )
        self.assertFalse(assess_evidence("كم نسبة البطالة فى مصر؟", [item]).sufficient)

    def test_explicit_national_rate_is_usable(self):
        item = _np(
            "الإحصاء: البطالة في مصر تسجل 6.4%",
            "أعلن الجهاز المركزي للتعبئة العامة والإحصاء أن معدل البطالة في مصر بلغ 6.4% خلال الربع الأخير وفق بيانات رسمية.",
        )
        self.assertTrue(assess_evidence("كم نسبة البطالة فى مصر؟", [item]).sufficient)

    def test_youth_only_rate_cannot_answer_generic_rate(self):
        item = _np("بطالة الشباب", "بلغت نسبة البطالة بين الشباب في مصر 18% وفق تقرير رسمي.")
        self.assertFalse(assess_evidence("كم نسبة البطالة فى مصر؟", [item]).sufficient)

    def test_other_year_rate_cannot_answer_explicit_year(self):
        item = _np(
            "البطالة 7%",
            "سجلت نسبة البطالة في مصر 7% خلال عام 2024 وفق الجهاز المركزي للتعبئة والإحصاء.",
        )
        self.assertFalse(assess_evidence("كم نسبة البطالة فى مصر في عام 2026؟", [item]).sufficient)

    def test_followup_preserves_subject_country_and_year(self):
        history = [
            {"role": "user", "content": "كم نسبة البطالة فى مصر؟"},
            {"role": "assistant", "content": "لا تتوفر أدلة كافية."},
        ]
        resolved, used = resolve_conversational_followup(
            "لا عاوزه اعرف نسبة البطالة السنه ديه كام؟", history
        )
        self.assertTrue(used)
        self.assertIn("بطالة", resolved)
        self.assertIn("مصر", resolved)
        self.assertIn(str(datetime.now().year), resolved)
        routed = route_query_fast_path("لا عاوزه اعرف نسبة البطالة السنه ديه كام؟", history)
        self.assertIn(str(datetime.now().year), routed.original_query)

    def test_unrelated_topic_does_not_inherit_followup_context(self):
        history = [{"role": "user", "content": "كم نسبة البطالة فى مصر؟"}]
        resolved, used = resolve_conversational_followup("ما أسعار الذهب اليوم؟", history)
        self.assertFalse(used)
        self.assertNotIn("بطالة", resolved)


class TestCaseGSpinsterhood(unittest.TestCase):
    def test_syrian_statistic_cannot_answer_egyptian_question(self):
        item = _np("العنوسة في سوريا", "بلغت نسبة العنوسة في سوريا 35% بين الفتيات وفق دراسات اجتماعية.")
        self.assertFalse(assess_evidence("نسبة العنوسة", [item]).sufficient)

    def test_divorce_article_cannot_answer_spinsterhood_rate(self):
        item = _np(
            "الطلاق المؤقت",
            "تحدث المقال عن أسباب الطلاق المؤقت وارتفاع حالات الانفصال بين الأزواج في مصر.",
        )
        self.assertFalse(assess_evidence("نسبة العنوسة", [item]).sufficient)

    def test_egyptian_statistic_is_usable(self):
        item = _np(
            "إحصائية مصرية",
            "بلغت نسبة العنوسة في مصر بين الفتيات اللاتي تجاوزن الثلاثين عاما 12% وفق الجهاز المركزي للتعبئة والإحصاء.",
        )
        self.assertTrue(assess_evidence("نسبة العنوسة", [item]).sufficient)


class TestCaseHHealthDigest(unittest.TestCase):
    crime = _np(
        "الحكم بالسجن على تاجر مخدرات في سوهاج",
        "قضت محكمة جنايات سوهاج بالسجن المشدد على متهم بالاتجار في المواد المخدرة بعد ضبطه وبحوزته كمية من المخدرات المؤثرة على الصحة العامة.",
        category="حوادث",
    )
    obituary = _np(
        "وفاة مذيع ليبي أثناء تقديم برنامجه الإذاعي",
        "توفي المذيع الليبي أثناء تقديم برنامجه على الهواء نتيجة هبوط حاد في الدورة الدموية استدعى نقله للمستشفى.",
        category="مجتمع",
    )
    mismatched_video = dict(
        source_type="youtube", title="عمليات عسكرية يمنية ضد الحوثيين", summary_generated="",
        chunks=["تم حرمان 94583 امرأة في سن الإنجاب من الخدمات الصحية الأساسية بسبب الحرب ونقص المستشفيات والأدوية."],
        published_at="2026-12-09", source_name="قناة",
    )
    legit = _np(
        "تحذير من وزارة الصحة بشأن أجهزة الاستنشاق للأطفال",
        "حذرت وزارة الصحة من الإفراط في استخدام أجهزة الاستنشاق للأطفال دون إشراف طبي.",
        date="2026-12-09T10:00:00+02:00", category="صحة",
    )

    def test_crime_story_excluded_from_health(self):
        self.assertFalse(_item_matches_domain(self.crime, "health"))

    def test_unrelated_obituary_excluded_from_health(self):
        self.assertFalse(_item_matches_domain(self.obituary, "health"))

    def test_mismatched_youtube_excluded_from_health(self):
        self.assertFalse(_item_matches_domain(self.mismatched_video, "health"))

    def test_legitimate_health_item_included(self):
        self.assertTrue(_item_matches_domain(self.legit, "health"))

    def test_funeral_obituary_excluded_from_health(self):
        item = _np(
            "تشييع جنازة الموسيقار هانى مهنا من مسجد الشرطة بالشيخ زايد عقب صلاة العصر",
            "توفي الموسيقار هاني مهنا وتم نقله إلى العناية المركزة بسبب أزمة صحية مفاجئة قبل وفاته.",
            category="فن",
        )
        self.assertFalse(_item_matches_domain(item, "health"))

    def test_factcheck_wording_excluded_from_health(self):
        item = _np(
            "جلا هشام وإياد الموجي يحسمان حقيقة ارتباطهما",
            "حسمت الفنانة جلا هشام الجدل المثار حول ارتباطهما، بعد نفيهما صحة الأنباء المتداولة عن وجود علاقة بينهما.",
            category="فن",
        )
        self.assertFalse(_item_matches_domain(item, "health"))

    def test_death_notice_with_incidental_illness_excluded(self):
        item = _np(
            "مياه على الرئة وضيق بالتنفس.. تفاصيل الأيام الأخيرة في حياة الموسيقار هاني مهنا",
            "رحل الموسيقار هاني مهنا عن عمر ناهز 79 عامًا بعد تعرضه لوعكة صحية شديدة.",
            category="صحة",
        )
        self.assertFalse(_item_matches_domain(item, "health"))

    def test_overview_title_uses_requested_end_date_and_discloses_partial(self):
        result = _build_domain_overview_answer(
            [self.legit, self.crime, self.obituary, self.mismatched_video],
            "health", timeframe_days=7,
            now=datetime(2026, 12, 10, 12, tzinfo=timezone.utc),
        )
        self.assertIsNotNone(result)
        self.assertIn("10 ديسمبر 2026", result["answer"])
        self.assertTrue(result["domain_overview"]["partial_coverage"])
        self.assertEqual(result["domain_overview"]["latest_date"], "2026-12-09")
        self.assertNotIn("مخدرات", result["answer"])
        self.assertNotIn("مذيع", result["answer"])


class TestPriorOpenCodeTasks(unittest.TestCase):
    def test_gem_wrong_location_rejected(self):
        giza = _np(
            "افتتاح المتحف المصري الكبير في الجيزة",
            "يقع المتحف المصري الكبير في الجيزة قرب أهرامات الجيزة واستقبل الزوار في حفل الافتتاح.",
            date="2026-01-01",
        )
        result = assess_evidence("ما تفاصيل حفل افتتاح المتحف المصري الكبير في أسوان عام 2026؟", [giza])
        self.assertFalse(result.sufficient)

    def test_usd_metadata_header_cannot_pass_finance_focus(self):
        item = _np(
            "نشرة اقتصادية",
            "[المصدر: موقع | القسم: اقتصاد | التاريخ: 2026-12-09 | الكيانات: سعر الدولار اليوم]",
            chunks=["[المصدر: موقع | القسم: اقتصاد | التاريخ: 2026-12-09 | الكيانات: سعر الدولار اليوم]"],
        )
        self.assertFalse(_item_finance_focus(item, "usd"))

    def test_usd_explicit_price_headline_passes(self):
        item = _np(
            "سعر الدولار اليوم مقابل الجنيه في البنوك",
            "سجل سعر الدولار اليوم في البنوك المصرية 47.50 جنيه للشراء.",
        )
        self.assertTrue(_item_finance_focus(item, "usd"))

    def test_minya_wrong_event_rejected(self):
        item = _np(
            "طقس معتدل وأمطار خفيفة في محافظة المنيا اليوم",
            "شهدت محافظة المنيا اليوم طقسا معتدلا مع سقوط أمطار خفيفة دون وقوع خسائر.",
        )
        self.assertFalse(assess_evidence("هل حدث إعصار في محافظة المنيا؟", [item]).sufficient)

    def test_minya_matching_event_accepted(self):
        item = _np(
            "إعصار يضرب محافظة المنيا",
            "ضرب إعصار محافظة المنيا اليوم وأسفر عن أضرار مادية واقتلاع أشجار في عدد من القرى.",
        )
        self.assertTrue(assess_evidence("هل حدث إعصار في محافظة المنيا؟", [item]).sufficient)


if __name__ == "__main__":
    unittest.main()
