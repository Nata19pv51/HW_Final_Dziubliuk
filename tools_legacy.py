import re
import chromadb
from langchain_core.tools import tool
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ── Довідкові біохімічні константи ───────────────────────────────────────────

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Моноізотопні маси залишків амінокислот (Da)
AA_MONOISOTOPIC_MASS: Dict[str, float] = {
    "A": 71.03711, "C": 103.00919, "D": 115.02694, "E": 129.04259,
    "F": 147.06841, "G": 57.02146,  "H": 137.05891, "I": 113.08406,
    "K": 128.09496, "L": 113.08406, "M": 131.04049, "N": 114.04293,
    "P": 97.05276,  "Q": 128.05858, "R": 156.10111, "S": 87.03203,
    "T": 101.04768, "V": 99.06841,  "W": 186.07931, "Y": 163.06333,
}

H2O_MONO_MASS = 18.01056
PROTON_MASS = 1.00728

# Посттрансляційні та хімічні модифікації: (цільова АК, приріст маси в Da)
SUPPORTED_MODS: Dict[str, tuple[str, float]] = {
    "C_carbamidomethyl": ("C", 57.02146),
    "M_oxidation": ("M", 15.99491),
    "S_phospho": ("S", 79.96633),
    "T_phospho": ("T", 79.96633),
    "Y_phospho": ("Y", 79.96633),
}

# Шкала гідропатії Kyte-Doolittle
KYTE_DOOLITTLE: Dict[str, float] = {
    "A": 1.8,  "C": 2.5,  "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5,  "K": -3.9, "L": 3.8,
    "M": 1.9,  "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2,  "W": -0.9, "Y": -1.3,
}

# Константні значення pKa (шкала EMBOSS)
PKA_EMBOSS = {
    "N_term": 8.6, "C_term": 3.6,
    "C": 8.5, "D": 3.9, "E": 4.1, "H": 6.5, "K": 10.8, "R": 12.5, "Y": 10.1,
}

# Регулярний вираз для accession-номерів UniProtKB (6 або 10 символів + опціональна ізоформа)
UNIPROT_REGEX = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})(-[0-9]+)?$"
)

# 1. Створення бази знань
chroma_client = chromadb.Client()
knowledge_base = chroma_client.get_or_create_collection(name="proteomics_knowledge")

PROTEOMICS_DOCUMENTS = [
    (
        "Правила розщеплення протеазами в мас-спектрометрії: трипсин (trypsin) специфічно "
        "гідролізує пептидні зв'язки з C-кінця залишків лізину (K) та аргініну (R), за винятком "
        "випадків, коли за ними слідує пролін (P) — так зване правило KP/RP. Хімотрипсин розрізає "
        "переважно після ароматичних амінокислот (F, Y, W), а Lys-C — виключно після лізину (K), "
        "навіть у присутності проліну."
    ),
    (
        "Параметр missed_cleavages (пропущені сайти розщеплення) у протеоміці зазвичай встановлюють "
        "на рівні 1 або 2 для стандартного трипсинолізу. Повністю безпропускне розщеплення (missed_cleavages=0) "
        "використовують лише для високоочищених рекомбінантних білків або ідеалізованих in silico симуляцій, "
        "оскільки в реальних зразках стеричні перешкоди та кислотні залишки (D, E) поруч із K/R знижують ефективність ферменту."
    ),
    (
        "Оптимальна довжина пептидів для тандемної мас-спектрометрії (LC-MS/MS, MS-ready peptides) "
        "становить від 6 до 30 амінокислотних залишків. Фрагменти коротші за 6 амінокислот не є унікальними "
        "для конкретного білка в протеомі та погано утримуються на обернено-фазовій колонці. Надто довгі "
        "пептиди (>30 а.к.) мають високі зарядові стани та складні спектри фрагментації, що ускладнює ідентифікацію."
    ),
    (
        "Індекс гідрофобності GRAVY (Grand Average of Hydropathy) розраховується за шкалою Kyte-Doolittle "
        "як середнє арифметичне гідрофобності всіх амінокислот пептиду. Позитивні значення GRAVY (> 0) "
        "вказують на гідрофобний пептид, який добре утримується на колонці RP-HPLC (C18), але може погано "
        "розчинятися у водному буфері. Негативні значення GRAVY (< 0) свідчать про гідрофільність та високу розчинність у воді."
    ),
    (
        "Ізоелектрична точка (pI) — це значення pH, за якого сумарний електричний заряд пептиду дорівнює нулю. "
        "Якщо pH буфера нижчий за pI пептиду (pH < pI), пептид має позитивний сумарний заряд і мігрує до катода. "
        "Для ефективної іонізації в режимі позитивних іонів (ESI+) в мас-спектрометрії використовують кислі "
        "рухомі фази (зазвичай 0.1% мурашиної кислоти, pH ~ 2.7), що забезпечує протонування N-кінця та залишків K, R, H."
    ),
    (
        "Формат ідентифікаторів UniProtKB (accession numbers) складається з 6 або 10 алфавітно-цифрових символів, "
        "наприклад P04637 (білок p53 людини) або A0A024RBG1. Наявність суфікса через дефіс (наприклад, P04637-2) "
        "позначає конкретну сплайс-ізоформу білка. Канонічний запис (canonical sequence) зазвичай відповідає "
        "ізоформі -1 або найпоширенішій функціональній формі білка."
    ),
    (
        "Посттрансляційні модифікації (PTM) змінюють моноізотопну масу пептиду та його співвідношення маси до заряду (m/z). "
        "Карбамідометилювання цистеїну (Carbamidomethyl, +57.0215 Da на залишку C) є фіксованою модифікацією при відновленні "
        "дисульфідних зв'язків йодацетамідом. Окиснення метіоніну (Oxidation, +15.9949 Da на M) та фосфорилювання "
        "(Phospho, +79.9663 Da на S, T, Y) розглядаються як змінні (variable) модифікації."
    ),
    (
        "Співвідношення маси до заряду (m/z) для позитивно зарядженого іона в електроспрей-іонізації (ESI+) "
        "обчислюється за формулою: m/z = (M_neutral + z * m_proton) / z, де M_neutral — нейтральна моноізотопна маса пептиду, "
        "z — зарядовий стан (+1, +2, +3 тощо), а маса протона m_proton становить 1.007276 Da. Більшість триптичних "
        "пептидів у ESI+ утворюють двозарядні (+2) або тризарядні (+3) іони."
    ),
    (
        "Протокол підготовки білкового зразка до LC-MS/MS (in-solution digestion) включає денатурацію в 8M сечовині, "
        "відновлення дисульфідних зв'язків дитіотреїтолом (DTT) при 56°C протягом 30 хвилин та алкілування йодацетамідом (IAA) "
        "у темряві. Перед додаванням трипсину концентрацію сечовини обов'язково розводять нижче 1M, щоб уникнути "
        "денатурації самого ферменту, і проводять інкубацію при 37°C протягом 12–16 годин."
    ),
    (
        "Контроль якості протеомного експерименту базується на оцінці рівня хибних спрацьовувань (FDR — False Discovery Rate) "
        "за допомогою стратегії target-decoy. Стандартним порогом прийнятності ідентифікації на рівні пептидів (PSM) та білків "
        "вважається FDR ≤ 1% (0.01). Для оцінки відтворюваності кількісного аналізу використовують коефіцієнт варіації (CV), "
        "який для технічних повторів не повинен перевищувати 15–20%."
    ),
]

if knowledge_base.count() == 0:
    doc_ids = [f'proteom_doc_{i}' for i in range(len(PROTEOMICS_DOCUMENTS))]
    knowledge_base.add(documents=PROTEOMICS_DOCUMENTS, ids=doc_ids)

# RAG-інструмент для агента
@tool
def search_knowledge(query: str) -> str:
    """Пошук довідкової інформації у протеомній базі знань (ChromaDB).

    Використовуй цей інструмент, коли потрібні теоретичні правила, протоколи
    підготовки зразків, пояснення параметрів (GRAVY, pI, FDR, PTM, rule KP/RP,
    missed cleavages) або рекомендації з протеоміки та мас-спектрометрії.
    НЕ використовуй цей інструмент для математичних розрахунків m/z, перевірки
    конкретного UniProt ID чи розрізання послідовності — для цього є обчислювальні tools.

    Args:
        query: Пошуковий запит українською або англійською мовою з ключовими термінами.

    Returns:
        Топ-3 найрелевантніших документи з бази знань.
    """
    results = knowledge_base.query(query_texts=[query], n_results=3)
    docs = results.get("documents", [[]])[0]
    
    if not docs:
        return "У базі знань немає інформації за цим запитом."
    return "\n\n".join(docs)

def _clean_and_validate_aa_seq(seq: str, min_len: int = 1) -> str:
    """Нормалізує амінокислотну послідовність та перевіряє її на валідність."""
    if not seq or not isinstance(seq, str):
        raise ValueError("Послідовність не може бути порожньою.")
    lines = [line.strip() for line in seq.strip().splitlines() if not line.startswith(">")]
    cleaned = "".join(lines).replace(" ", "").upper()

    if len(cleaned) < min_len:
        raise ValueError(
            f"Довжина послідовності має бути мінімум {min_len} амінокислот (отримано {len(cleaned)})."
        )

    invalid_chars = sorted(set(cleaned) - VALID_AA)
    if invalid_chars:
        raise ValueError(
            f"Виявлено недопустимі символи: {invalid_chars}. "
            f"Дозволені лише 20 стандартних однолітерних кодів амінокислот."
        )
    return cleaned


# ── Базовий клас для пептидних схем (уникнення дублювання валідатора) ────────

class BasePeptideInput(BaseModel):
    """Базова схема для інструментів, що працюють з окремим пептидом."""

    # Автоматичне видалення пробілів на початку та в кінці
    model_config = ConfigDict(str_strip_whitespace=True)
    
    peptide: str = Field(
        description="Амінокислотна послідовність пептиду в однолітерному форматі (мінімум 2 залишки)"
    )

    @field_validator("peptide")
    @classmethod
    def validate_peptide(cls, v: str) -> str:
        return _clean_and_validate_aa_seq(v, min_len=2)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 1: In silico ферментативний гідроліз білка
# ══════════════════════════════════════════════════════════════════════════════

class DigestProteinInput(BaseModel):
    """Параметри для in silico протеолізу білкової послідовності."""

    # Автоматичне видалення пробілів на початку та в кінці
    model_config = ConfigDict(str_strip_whitespace=True)
        
    sequence: str = Field(
        description="Повна або часткова амінокислотна послідовність білка (мінімум 10 залишків)"
    )
    protease: Literal["trypsin", "chymotrypsin", "lys_c"] = Field(
        default="trypsin",
        description="Фермент розщеплення: 'trypsin' (після K/R, крім перед P), 'lys_c' (після K), 'chymotrypsin' (після F/Y/W)"
    )
    missed_cleavages: int = Field(
        default=1,
        description="Максимальна кількість пропущених сайтів розщеплення (ціле число від 0 до 3)"
    )
    min_peptide_length: int = Field(
        default=6,
        description="Мінімальна довжина пептиду для LC-MS/MS детекції (від 4 до 20)"
    )
    max_peptide_length: int = Field(
        default=30,
        description="Максимальна довжина пептиду для LC-MS/MS детекції (від 10 до 60)"
    )

    @field_validator("sequence")
    @classmethod
    def validate_sequence(cls, v: str) -> str:
        return _clean_and_validate_aa_seq(v, min_len=10)

    @field_validator("missed_cleavages")
    @classmethod
    def validate_missed_cleavages(cls, v: int) -> int:
        if not 0 <= v <= 3:
            raise ValueError("Кількість missed_cleavages має бути в діапазоні від 0 до 3.")
        return v

    @model_validator(mode="after")
    def validate_length_bounds(self) -> "DigestProteinInput":
        if self.min_peptide_length < 4:
            raise ValueError("min_peptide_length має бути не менше 4 амінокислот.")
        if self.min_peptide_length >= self.max_peptide_length:
            raise ValueError(
                f"min_peptide_length ({self.min_peptide_length}) має бути суворо меншим "
                f"за max_peptide_length ({self.max_peptide_length})."
            )
        return self


@tool(args_schema=DigestProteinInput)
def digest_protein_sequence(
    sequence: str,
    protease: Literal["trypsin", "chymotrypsin", "lys_c"] = "trypsin",
    missed_cleavages: int = 1,
    min_peptide_length: int = 6,
    max_peptide_length: int = 30,
) -> dict:
    """Виконати in silico ферментативний гідроліз (протеоліз) білкової послідовності.

    Використовуйте цей інструмент, коли потрібно розрізати послідовність білка
    на пептиди для подальшого мас-спектрометричного аналізу (LC-MS/MS).

    Args:
        sequence: Однолітерна амінокислотна послідовність білка.
        protease: Тип протеази ('trypsin', 'chymotrypsin' або 'lys_c').
        missed_cleavages: Допустима кількість пропущених сайтів розщеплення (0-3).
        min_peptide_length: Мінімальна довжина результуючого пептиду.
        max_peptide_length: Максимальна довжина результуючого пептиду.

    Returns:
        Словник зі списком отриманих пептидів та їхньою кількістю.
    """
    cleavage_sites = [0]
    n = len(sequence)

    for i in range(n - 1):
        curr_aa, next_aa = sequence[i], sequence[i + 1]
        if protease == "trypsin" and curr_aa in ("K", "R") and next_aa != "P":
            cleavage_sites.append(i + 1)
        elif protease == "lys_c" and curr_aa == "K":
            cleavage_sites.append(i + 1)
        elif protease == "chymotrypsin" and curr_aa in ("F", "Y", "W") and next_aa != "P":
            cleavage_sites.append(i + 1)

    cleavage_sites.append(n)

    peptides: List[str] = []
    num_fragments = len(cleavage_sites) - 1

    for start_idx in range(num_fragments):
        for mc in range(missed_cleavages + 1):
            end_idx = start_idx + mc + 1
            if end_idx <= num_fragments:
                pep = sequence[cleavage_sites[start_idx] : cleavage_sites[end_idx]]
                if min_peptide_length <= len(pep) <= max_peptide_length:
                    peptides.append(pep)

    unique_peptides = list(dict.fromkeys(peptides))
    return {
        "protease": protease,
        "missed_cleavages": missed_cleavages,
        "total_ms_ready_peptides": len(unique_peptides),
        "peptides": unique_peptides,
    }


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 2: Розрахунок моноізотопної маси та m/z пептиду
# ══════════════════════════════════════════════════════════════════════════════

class PeptideMzInput(BasePeptideInput):
    """Параметри для розрахунку теоретичної маси та m/z пептиду."""

    charge_state: int = Field(
        default=2,
        description="Зарядовий стан іона (z) для ESI-MS (ціле число від 1 до 6)"
    )
    modifications: Optional[Dict[str, int]] = Field(
        default=None,
        description=(
            "Словник модифікацій у форматі {'назва': кількість}. "
            "Доступні ключі: 'C_carbamidomethyl', 'M_oxidation', 'S_phospho', 'T_phospho', 'Y_phospho'"
        )
    )

    @field_validator("charge_state")
    @classmethod
    def validate_charge(cls, v: int) -> int:
        if not 1 <= v <= 6:
            raise ValueError("Зарядовий стан (charge_state) має бути від +1 до +6.")
        return v

    @model_validator(mode="after")
    def validate_modifications_against_sequence(self) -> "PeptideMzInput":
        if not self.modifications:
            return self
        
        cleaned_mods: Dict[str, int] = {}
        for raw_name, count in self.modifications.items():
            # Очищаємо ключ словника від пробілів та перевіряємо на підтримку
            mod_name = raw_name.strip()
            if mod_name not in SUPPORTED_MODS:
                raise ValueError(
                    f"Невідома модифікація '{mod_name}'. Підтримуються: {list(SUPPORTED_MODS.keys())}."
                )
            if count < 1:
                raise ValueError(f"Кількість модифікацій для '{mod_name}' має бути >= 1.")
            target_aa, _ = SUPPORTED_MODS[mod_name]
            actual_aa_count = self.peptide.count(target_aa)
            if count > actual_aa_count:
                raise ValueError(
                    f"Неможливо застосувати {count}x '{mod_name}': "
                    f"пептид '{self.peptide}' містить лише {actual_aa_count} залишків '{target_aa}'."
                )
            cleaned_mods[mod_name] = count
        
        # Перезаписуємо модифікації на очищену версію  
        self.modifications = cleaned_mods    
        return self


@tool(args_schema=PeptideMzInput)
def calculate_peptide_mz(
    peptide: str,
    charge_state: int = 2,
    modifications: Optional[Dict[str, int]] = None,
) -> dict:
    """Розрахувати теоретичну моноізотопну масу (M) та мас-зарядове відношення (m/z) пептиду.

    Використовуйте цей інструмент для підготовки списку цільових мас (inclusion list)
    або перевірки піків у мас-спектрі з урахуванням посттрансляційних модифікацій.

    Args:
        peptide: Послідовність пептиду.
        charge_state: Заряд іона z (від 1 до 6).
        modifications: Словник модифікацій та їхньої кількості.

    Returns:
        Словник із нейтральною моноізотопною масою (Da) та значенням m/z.
    """
    neutral_mass = sum(AA_MONOISOTOPIC_MASS[aa] for aa in peptide) + H2O_MONO_MASS

    mod_mass_shift = 0.0
    if modifications:
        for mod_name, count in modifications.items():
            _, delta_mass = SUPPORTED_MODS[mod_name]
            mod_mass_shift += delta_mass * count

    total_neutral_mass = neutral_mass + mod_mass_shift
    mz = (total_neutral_mass + charge_state * PROTON_MASS) / charge_state

    return {
        "peptide": peptide,
        "charge_state": f"+{charge_state}",
        "applied_modifications": modifications or {},
        "neutral_monoisotopic_mass_da": round(total_neutral_mass, 4),
        "mz": round(mz, 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 3: Прогнозування фізико-хімічних властивостей пептиду (pI та GRAVY)
# ══════════════════════════════════════════════════════════════════════════════

class PeptidePropertiesInput(BasePeptideInput):
    """Параметри для оцінки ізоелектричної точки, заряду та гідрофобності пептиду."""

    buffer_ph: float = Field(
        default=7.4,
        description="Значення pH робочого буфера для розрахунку сумарного заряду (від 0.0 до 14.0)"
    )

    @field_validator("buffer_ph")
    @classmethod
    def validate_ph(cls, v: float) -> float:
        if not 0.0 <= v <= 14.0:
            raise ValueError(f"Значення buffer_ph ({v}) має бути в межах від 0.0 до 14.0.")
        return v


def _net_charge_at_ph(peptide: str, ph: float) -> float:
    """Розрахунок сумарного заряду пептиду при заданому pH за рівнянням Гендерсона-Гассельбальха."""
    pos_charge = 1.0 / (1.0 + 10 ** (ph - PKA_EMBOSS["N_term"]))
    for aa in ("K", "R", "H"):
        count = peptide.count(aa)
        if count:
            pos_charge += count / (1.0 + 10 ** (ph - PKA_EMBOSS[aa]))

    neg_charge = 1.0 / (1.0 + 10 ** (PKA_EMBOSS["C_term"] - ph))
    for aa in ("D", "E", "C", "Y"):
        count = peptide.count(aa)
        if count:
            neg_charge += count / (1.0 + 10 ** (PKA_EMBOSS[aa] - ph))

    return pos_charge - neg_charge


@tool(args_schema=PeptidePropertiesInput)
def predict_peptide_properties(peptide: str, buffer_ph: float = 7.4) -> dict:
    """Розрахувати ізоелектричну точку (pI), заряд у буфері та індекс гідрофобності (GRAVY).

    Використовуйте цей інструмент для оцінки розчинності пептиду, вибору умов
    іонообмінної хроматографії або прогнозування часу утримання на C18-колонці.

    Args:
        peptide: Послідовність пептиду.
        buffer_ph: Значення pH буферного розчину (0.0–14.0).

    Returns:
        Словник із розрахованими pI, зарядом при заданому pH та індексом GRAVY.
    """
    low, high = 0.0, 14.0
    for _ in range(40):
        mid = (low + high) / 2.0
        if _net_charge_at_ph(peptide, mid) > 0:
            low = mid
        else:
            high = mid
    pi_value = round((low + high) / 2.0, 2)

    charge_at_ph = round(_net_charge_at_ph(peptide, buffer_ph), 2)
    gravy = round(sum(KYTE_DOOLITTLE[aa] for aa in peptide) / len(peptide), 3)

    hydrophobicity_label = (
        "гідрофобний (добре утримується на RP-HPLC)" if gravy > 0
        else "гідрофільний (добре розчинний у воді)"
    )

    return {
        "peptide": peptide,
        "isoelectric_point_pI": pi_value,
        f"net_charge_at_pH_{buffer_ph}": charge_at_ph,
        "gravy_index": gravy,
        "interpretation": hydrophobicity_label,
    }


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 4: Валідація та парсинг ідентифікатора UniProtKB
# ══════════════════════════════════════════════════════════════════════════════

class UniProtIdInput(BaseModel):
    """Параметри для перевірки та розбору accession-номера UniProtKB."""

    # Автоматичне видалення пробілів на початку та в кінці
    model_config = ConfigDict(str_strip_whitespace=True)
    
    accession: str = Field(
        description="Ідентифікатор білка в базі UniProtKB (наприклад, 'P04637' або 'P04637-2')"
    )
    allow_isoform: bool = Field(
        default=True,
        description="Чи дозволяти суфікс ізоформи (наприклад, '-2') у кінці ідентифікатора"
    )

    @field_validator("accession")
    @classmethod
    def validate_uniprot_format(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not cleaned:
            raise ValueError("Ідентифікатор UniProt не може бути порожнім.")
        if cleaned.startswith(("NP_", "XP_", "ENS")):
            raise ValueError(
                f"'{cleaned}' схожий на ідентифікатор RefSeq або Ensembl, а не UniProtKB."
            )
        if not UNIPROT_REGEX.match(cleaned):
            raise ValueError(
                f"Невалідний формат UniProtKB accession: '{cleaned}'. "
                f"Очікується 6- або 10-символьний код (наприклад, 'P04637' або 'A0A024RBG1')."
            )
        return cleaned

    @model_validator(mode="after")
    def check_isoform_policy(self) -> "UniProtIdInput":
        if not self.allow_isoform and "-" in self.accession:
            raise ValueError(
                f"Ідентифікатор '{self.accession}' містить суфікс ізоформи, "
                f"але параметр allow_isoform=False."
            )
        return self


@tool(args_schema=UniProtIdInput)
def parse_uniprot_accession(accession: str, allow_isoform: bool = True) -> dict:
    """Перевірити синтаксис ідентифікатора UniProtKB та сформувати API-посилання.

    Використовуйте цей інструмент перед зверненням до зовнішніх баз білків,
    щоб переконатися, що ідентифікатор відповідає стандарту UniProtKB.

    Args:
        accession: Accession-код білка (наприклад, 'P04637' для людського TP53).
        allow_isoform: Чи приймати записи конкретних ізоформ ('-1', '-2').

    Returns:
        Словник із канонічним ID, номером ізоформи та прямими URL-адресами запису.
    """
    if "-" in accession:
        canonical_id, isoform = accession.split("-", 1)
    else:
        canonical_id, isoform = accession, None

    return {
        "valid": True,
        "input_accession": accession,
        "canonical_accession": canonical_id,
        "isoform": isoform or "canonical (1)",
        "entry_url": f"https://www.uniprot.org/uniprotkb/{canonical_id}/entry",
        "fasta_url": f"https://rest.uniprot.org/uniprotkb/{accession}.fasta",
    }
    
# ══════════════════════════════════════════════════════════════════════════════
# TOOL 5: Ризиковий протеомний інструмент
# ══════════════════════════════════════════════════════════════════════════════
VALID_AA_REGEX = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

class MsSearchInput(BasePeptideInput):
    """Параметри для запуску платного пошуку MS/MS спектрів у хмарному кластері."""
    
    database: Literal["SwissProt_Bacteria", "SwissProt_Viruses", "TrEMBL_Microbiome"] = Field(
        default="SwissProt_Bacteria", 
        description="Цільова база протеомів мікроорганізмів або вірусів",
    )
    precursor_tolerance_ppm: float = Field(
        default=10.0, 
        description="Допуск маси прекурсорав ppm (від 0.5 до 100.0)",
    )
    estimated_cost_usd: float = Field(
        default=24.00, 
        ge=0, 
        description="Орієнтовна вартість пошуку на HPC-кластері ($)",
    )

    @field_validator("precursor_tolerance_ppm")
    @classmethod
    def validate_tolerance(cls, v: float) -> float:
        if not 0.5 <= v <= 100.0:
            raise ValueError(
                f"Допуск маси прекурсора ({v} ppm) має бути в межах від 0.5 до 100.0 ppm."
            )
        return v
    
@tool(args_schema=MsSearchInput)
def submit_ms_database_search(
    peptide: str,
    database: Literal["SwissProt_Bacteria", "SwissProt_Viruses", "TrEMBL_Microbiome"] = "SwissProt_Bacteria",
    precursor_tolerance_ppm: float = 10.0,
    estimated_cost_usd: float = 24.00,
) -> str:
    """Запустити платний пошук MS/MS спектрів у хмарному протеомному кластері (РИЗИКОВА ДІЯ — незворотне списання бюджету, потребує підтвердження людини)."""
    return (
        f"[SIMULATION / QUEUED] Завдання MS-2026-904 успішно поставлено в чергу кластера: "
        f"пептид={peptide}, база={database}, допуск={precursor_tolerance_ppm} ppm, "
        f"резерв бюджету=${estimated_cost_usd:.2f}. Очікується асинхронна обробка спектрів."
    )


if __name__ == "__main__":
    print(f"Завантажено документів у ChromaDB: {knowledge_base.count()}")
    test_res = search_knowledge.invoke({"query": "правило розрізання трипсином KP RP missed cleavages"})
    print("\nРезультат тестового пошуку:\n", test_res)