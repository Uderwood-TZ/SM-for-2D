import csv
from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple


def bilayer_require(actual, expected, name):
    if actual != expected:
        raise ValueError(f"{name}: obtained {actual}, expected {expected}")


def hubbard_branch_map(word):
    first = (word & 0b101101101).bit_count() % 2
    second = (word & 0b010010010).bit_count() % 2
    return word ^ (first * 0b001001000) ^ (second * 0b100100101)


def vertex_input(lines, vertex):
    u, v, w = (lines[i] for i in vertex)
    return (u << 6) | (v << 3) | w


def railway_frequency_maps():
    vertices = ((0, 1, 2), (0, 3, 4), (1, 3, 5), (2, 4, 5))
    maps = []
    for order in (range(3, -1, -1), range(4)):
        columns = [[] for _ in vertices]
        for bit in range(18):
            basis_word = 1 << bit
            lines = [(basis_word >> shift) & 7 for shift in (15, 12, 9, 6, 3, 0)]
            for j in order:
                vertex = vertices[j]
                local = vertex_input(lines, vertex)
                columns[j].append(local)
                image = hubbard_branch_map(local)
                for i, shift in zip(vertex, (6, 3, 0)):
                    lines[i] = (image >> shift) & 7
        for vertex_columns in columns:
            pullbacks = []
            for label in range(512):
                frequency = sum(
                    ((label & column).bit_count() % 2) << bit
                    for bit, column in enumerate(vertex_columns)
                )
                pullbacks.append(frequency)
            bilayer_require(len(set(pullbacks)), 512, "injective frequency map")
            maps.append(pullbacks)
    return maps


def line_seed(up, down, shift):
    return ((up << 9) | down) << shift


def onsite_closure(maps):
    inverses = [{f: label for label, f in enumerate(mapping)} for mapping in maps]
    seeds = {line_seed(u, d, 6) for u, d in product(range(8), repeat=2)}
    closure = set(seeds)
    queue = deque(sorted(seeds))
    while queue:
        current = queue.popleft()
        up, down = divmod(current, 512)
        for mapping in maps:
            up_frequency, down_frequency = mapping[up], mapping[down]
            for inverse in inverses:
                if up_frequency in inverse and down_frequency in inverse:
                    label = (inverse[up_frequency] << 9) | inverse[down_frequency]
                    if label not in closure:
                        closure.add(label)
                        queue.append(label)
    return sorted(closure)


def split_label(label):
    return tuple(format((label >> shift) & 7, "03b") for shift in (15, 12, 9, 6, 3, 0))


def onsite_coefficient(label):
    groups = split_label(label)
    if groups[0] == groups[1] == groups[3] == groups[4] == "000":
        zeros = {"000", "010", "101", "111"}
        if label != 0 and groups[2] in zeros and groups[5] in zeros:
            return 0
    au1, au2, au3 = map(int, groups[0])
    bu1, bu2, bu3 = map(int, groups[1])
    cu1, cu2, cu3 = map(int, groups[2])
    ad1, ad2, ad3 = map(int, groups[3])
    bd1, bd2, bd3 = map(int, groups[4])
    cd1, cd2, cd3 = map(int, groups[5])
    exponent = (
        au3 + bu3 + cu3 + ad3 + bd3 + cd3
        + au1 * (bu1 + cu1 + cu2 + bd1 + bd3 + cd2)
        + au2 * (bu1 + bu3 + cu1 + cu3 + bd1 + bd3 + cd1 + cd3)
        + bu1 * (ad1 + ad3 + cd1)
        + ad1 * (bd1 + cd1 + cd2)
        + ad2 * (bd1 + bd3 + cd1 + cd3)
        + au1 * bu1 * ad1 + au1 * bu1 * bd1 + au1 * ad1 * bd1
        + bu1 * ad1 * bd1 + au1 * bu1 * ad1 * bd1
    )
    return (-1) ** (exponent % 2)


def extend_modular_basis(basis, coefficients, prime):
    row = {j: v % prime for j, v in coefficients.items() if v % prime}
    while row:
        pivot = min(row)
        factor = row[pivot]
        if pivot not in basis:
            inverse = pow(factor, -1, prime)
            basis[pivot] = {j: (inverse * v) % prime for j, v in row.items()}
            return
        for j, v in basis[pivot].items():
            reduced = (row.get(j, 0) - factor * v) % prime
            if reduced:
                row[j] = reduced
            else:
                row.pop(j, None)


def sign_character(label, argument):
    return (-1) ** ((label & argument).bit_count() % 2)


def verify_bilayer(out):
    maps = railway_frequency_maps()
    labels = onsite_closure(maps)
    bilayer_require(len(labels), 358, "closure size")
    coefficients = [onsite_coefficient(label) for label in labels]
    multiplicities = Counter(coefficients)
    bilayer_require(multiplicities, {1: 175, -1: 168, 0: 15}, "coefficient counts")
    column_for = {label: j for j, label in enumerate(labels)}
    out.write("BILAYER FOURIER CERTIFICATE\n")
    out.write("Three-bit words have their first bit at the left. Column numbers begin at 1.\n")
    out.write("The coefficient of a Walsh character in Phi_U is epsilon/2^18.\n")
    out.write("All labels outside the listed closure have epsilon = 0.\n")
    out.write("index\tA_up\tB_up\tC_up\tA_down\tB_down\tC_down\tepsilon\n")
    table = []
    for j, (label, coefficient) in enumerate(zip(labels, coefficients), start=1):
        groups = split_label(label)
        table.append((groups, coefficient))
        out.write("\t".join((str(j), *groups, str(coefficient))) + "\n")
    out.write(f"closure={len(labels)}  plus={multiplicities[1]}  minus={multiplicities[-1]}  zero={multiplicities[0]}\n")
    out.write("\nPULLBACK FREQUENCIES\n")
    out.write("Each 36-bit frequency contains the six ordered lines of the up spin followed by the six of the down spin.\n")
    out.write("column\tL123\tL145\tL246\tL356\tR123\tR145\tR246\tR356\n")
    incidence = defaultdict(Counter)
    active_frequencies = set()
    for j, label in enumerate(labels):
        up, down = divmod(label, 512)
        frequencies = [(mapping[up] << 18) | mapping[down] for mapping in maps]
        out.write("\t".join([str(j + 1)] + [format(f, "036b") for f in frequencies]) + "\n")
        for k, frequency in enumerate(frequencies):
            incidence[frequency][j] += 1 if k < 4 else -1
        if coefficients[j] != 0:
            active_frequencies.update(frequencies)

    bilayer_require(len(incidence), 1363, "distinct frequencies from the full closure")
    bilayer_require(len(active_frequencies), 1348, "distinct frequencies from nonzero coefficients")
    out.write("\nINTEGER INCIDENCE EQUATIONS\n")
    out.write("The entry j:c denotes C[frequency,j]=c. Unlisted entries vanish.\n")
    out.write("The support flag is 1 if a nonzero Fourier coefficient generates this frequency on either path.\n")
    out.write("frequency\tsupport_flag\tnonzero_entries\tinteger_residual\n")
    prime = 65537
    basis = {}
    for frequency, row in sorted(incidence.items()):
        residual = sum(v * coefficients[j] for j, v in row.items())
        bilayer_require(residual, 0, f"incidence residual at {frequency:036b}")
        entries = " ".join(f"{j + 1}:{v}" for j, v in sorted(row.items()) if v)
        out.write(f"{frequency:036b}\t{int(frequency in active_frequencies)}\t{entries or '-'}\t{residual}\n")
        extend_modular_basis(basis, row, prime)
    rank_incidence = len(basis)
    bilayer_require(rank_incidence, 288, "incidence rank")
    out.write(f"closure_frequencies={len(incidence)}  support_frequencies={len(active_frequencies)}  all_integer_residuals=0\n")
    out.write("\nA AND B LINE MARGINALS\n")
    out.write("Each marginal row is an unnormalized six-bit Walsh row on its 64 line-seed columns, divided by 64.\n")
    out.write("line\tup\tdown\tmarginal\texpected\n")
    for line, shift in (("A", 6), ("B", 3)):
        seed_columns = {(r, s): column_for[line_seed(r, s, shift)] for r, s in product(range(8), repeat=2)}
        for (r, s), j in seed_columns.items():
            bilayer_require(coefficients[j], (-1) ** ((r & 1) + (s & 1)), f"{line}-line seed sign")
        for up, down in product(range(8), repeat=2):
            row = {j: sign_character((r << 3) | s, (up << 3) | down) for (r, s), j in seed_columns.items()}
            value = Fraction(sum(v * coefficients[j] for j, v in row.items()), 64)
            expected = int(up == down == 1)
            bilayer_require(value, expected, f"{line}-line marginal at {up:03b},{down:03b}")
            out.write(f"{line}\t{up:03b}\t{down:03b}\t{value}\t{expected}\n")
            extend_modular_basis(basis, row, prime)
    rank_marginals = len(basis)
    bilayer_require(rank_marginals, 355, "incidence and marginal rank")
    out.write("\nGAUGE CONSTRAINTS\n")
    out.write("column\tlabel\tepsilon\n")
    for up, down in ((0, 2), (2, 0), (2, 2)):
        label = (up << 9) | down
        j = column_for[label]
        bilayer_require(coefficients[j], 0, "gauge coefficient")
        extend_modular_basis(basis, {j: 1}, prime)
        out.write(f"{j + 1}\t{' '.join(split_label(label))}\t{coefficients[j]}\n")
    rank_gauge = len(basis)
    bilayer_require(rank_gauge, 358, "full constrained rank")
    out.write(f"ranks modulo {prime}: incidence={rank_incidence}, with marginals={rank_marginals}, with gauges={rank_gauge}\n")
    out.write("\nCONNECTED MIXED DIFFERENCE\n")
    out.write("The four rows have common denominator 2^18. R acts separately on the two nine-bit spin words.\n")
    out.write("up\tdown\tPhi_numerator\tPhi_after_R_numerator\tS_numerator\tmixed_sign\n")
    mixed = 0
    star = 0b000010000
    for up, down, sign in ((star, star, 1), (star, 0, -1), (0, star, -1), (0, 0, 1)):
        argument = (up << 9) | down
        image = (hubbard_branch_map(up) << 9) | hubbard_branch_map(down)
        before = sum(c * sign_character(label, argument) for label, c in zip(labels, coefficients))
        after = sum(c * sign_character(label, image) for label, c in zip(labels, coefficients))
        mixed += sign * (before + after)
        out.write(f"{up:09b}\t{down:09b}\t{before}\t{after}\t{before + after}\t{sign}\n")
    bilayer_require(mixed, 8, "mixed-difference numerator")
    out.write(f"mixed_difference={mixed}/2^18 = {Fraction(mixed, 2**18)}\n\n")
    return table


class JetInteger(NamedTuple):
    real: int
    imag: int

    def __add__(self, other):
        return JetInteger(self.real + other.real, self.imag + other.imag)

    def __sub__(self, other):
        return JetInteger(self.real - other.real, self.imag - other.imag)

    def __mul__(self, other):
        if isinstance(other, int):
            return JetInteger(self.real * other, self.imag * other)
        return JetInteger(self.real * other.real - self.imag * other.imag,
                          self.real * other.imag + self.imag * other.real)

    def format(self, denominator):
        real = Fraction(self.real, denominator)
        imag = Fraction(self.imag, denominator)
        if not imag:
            return str(real)
        magnitude = abs(imag)
        numerator = "" if magnitude.numerator == 1 else str(magnitude.numerator)
        divisor = "" if magnitude.denominator == 1 else "/" + str(magnitude.denominator)
        unit = numerator + "i" + divisor
        if not real:
            return ("-" if imag < 0 else "") + unit
        return str(real) + ("-" if imag < 0 else "+") + unit


JET_ZERO = JetInteger(0, 0)


class JetTerm(NamedTuple):
    origin: int
    channel: str
    block: str
    physical: int
    memory: tuple
    numerator: JetInteger

    def label(self):
        return f"{self.origin}:{self.channel}"


def jet_word(indices):
    return sum(1 << index for index in indices)


def jet_word_text(mask):
    return "{" + ",".join(str(i) for i in range(mask.bit_length()) if mask >> i & 1) + "}"


def jet_clifford_sign(left, right):
    parity = 0
    while left:
        bit = left & -left
        parity ^= (right & (bit - 1)).bit_count() & 1
        left ^= bit
    return -1 if parity else 1


def jet_memory_product(left, right):
    lx, lz = left
    rx, rz = right
    sign = -1 if (lz & rx).bit_count() % 2 else 1
    return (lx ^ rx, lz ^ rz), sign


def jet_memory_text(memory):
    x, z = memory
    return f"X{jet_word_text(x)}Z{jet_word_text(z)}"


def jet_memory_trace(memory, twist):
    if memory not in twist:
        return 0
    return jet_memory_product(memory, memory)[1]


def jet_channels():
    terms = []
    for origin in range(16):
        x, y = divmod(origin, 4)
        for direction, neighbour in (("x", 4 * ((x + 1) % 4) + y),
                                     ("y", 4 * x + (y + 1) % 4)):
            block = "A" if direction == "x" else "B"
            for spin, name in enumerate(("up", "down")):
                for component in (0, 1):
                    left = 4 * origin + 2 * spin + component
                    right = 4 * neighbour + 2 * spin + 1 - component
                    coefficient = JetInteger(0, 2 * component - 1)
                    if left > right:
                        coefficient *= -1
                    if direction == "x":
                        xmask = (1 if component == 0 else 6) << (3 * spin)
                        memory = (xmask, 0)
                    else:
                        zmask = (1 if component == 0 else 4) << (3 * spin)
                        memory = (0, zmask)
                    channel = f"{direction}.{name}.{component}"
                    terms.append(JetTerm(origin, channel, block, jet_word((left, right)),
                                         memory, coefficient))
        onsite = jet_word(range(4 * origin, 4 * origin + 4))
        terms.append(JetTerm(origin, "U", "A", onsite, (5 | (5 << 3), 0), JetInteger(-2, 0)))
    return terms


def jet_nonzero(polynomial):
    return {word: value for word, value in polynomial.items() if value != JET_ZERO}


def jet_log_polynomial(out, name, polynomial, denominator):
    out.write(f"\n{name}, complete nonzero canonical coefficients ({len(polynomial)} terms)\n")
    out.write("Majorana_indices\tcoefficient\n")
    for word, coefficient in sorted(polynomial.items()):
        out.write(f"{jet_word_text(word)}\t{coefficient.format(denominator)}\n")


def jet_slots(terms, order):
    return [[term for term in terms if term.origin == site and term.block == block]
            for site in order for block in ("B", "A")]


def jet_second_coefficient(slots, twist):
    coefficient = defaultdict(lambda: JET_ZERO)
    for first_slot, second_slot in combinations(slots, 2):
        for first in first_slot:
            for second in second_slot:
                memory, sign = jet_memory_product(first.memory, second.memory)
                contraction = sign * jet_memory_trace(memory, twist)
                if contraction:
                    physical = first.physical ^ second.physical
                    clifford = jet_clifford_sign(first.physical, second.physical)
                    coefficient[physical] += first.numerator * second.numerator * (clifford * contraction)
    return jet_nonzero(coefficient)


def jet_target_commutator(out, label, first, second, target):
    out.write(f"\n{label}, target M{jet_word_text(target)}\n")
    out.write("One row for every occupied first word J. Only K = J xor target can contribute.\n")
    out.write("J\tfirst_coeff\tK\tsecond_coeff\tsign_JK\tsign_KJ\tcommutator_contribution\n")
    total = JET_ZERO
    for j, first_value in sorted(first.items()):
        k = j ^ target
        second_value = second.get(k, JET_ZERO)
        forward = jet_clifford_sign(j, k)
        reverse = jet_clifford_sign(k, j)
        contribution = first_value * second_value * (forward - reverse)
        total += contribution
        out.write(f"{jet_word_text(j)}\t{first_value.format(2)}\t{jet_word_text(k)}\t"
                  f"{second_value.format(4)}\t{forward}\t{reverse}\t{contribution.format(8)}\n")
    out.write(f"TOTAL {label} = {total.format(8)}\n")
    return total


def jet_target_third(out, label, slots, target, twist):
    by_physical = defaultdict(list)
    for position, slot in enumerate(slots):
        for term in slot:
            by_physical[term.physical].append((position, term))
    out.write(f"\nThird Taylor coefficient, {label}, target M{jet_word_text(target)}\n")
    out.write("Positions are numbered from 0 in the ordered list of B,A blocks.\n")
    out.write("All triples with the required symmetric difference are listed, including zero traces.\n")
    out.write("positions\tfactors\tphysical_sign\tmemory_word\tmemory_product_sign\t"
              "normalized_twisted_trace_of_word\tcontribution\n")
    total = JET_ZERO
    matches = 0
    nonzero = 0
    for (i, first_slot), (j, second_slot) in combinations(enumerate(slots), 2):
        for first in first_slot:
            for second in second_slot:
                first_two = first.physical ^ second.physical
                for k, third in by_physical.get(first_two ^ target, ()):
                    if k <= j:
                        continue
                    matches += 1
                    physical_sign = (jet_clifford_sign(first.physical, second.physical)
                                     * jet_clifford_sign(first_two, third.physical))
                    pair_memory, pair_sign = jet_memory_product(first.memory, second.memory)
                    memory, last_sign = jet_memory_product(pair_memory, third.memory)
                    trace = jet_memory_trace(memory, twist)
                    sign = physical_sign * pair_sign * last_sign * trace
                    contribution = first.numerator * second.numerator * third.numerator * sign
                    total += contribution
                    nonzero += contribution != JET_ZERO
                    out.write(f"{i},{j},{k}\t{first.label()};{second.label()};{third.label()}\t"
                              f"{physical_sign}\t{jet_memory_text(memory)}\t{pair_sign * last_sign}\t"
                              f"{trace}\t{contribution.format(8)}\n")
    triple_count = sum(len(a) * len(b) * len(c) for a, b, c in combinations(slots, 3))
    out.write(f"All third-order terms: {triple_count}; matching target: {matches}; "
              f"nonzero contributions: {nonzero}.\n")
    out.write(f"TOTAL [M{jet_word_text(target)}] Theta3 ({label}) = {total.format(8)}\n")
    return total


def verify_jets(out):
    terms = jet_channels()
    memories = {term.channel: term.memory for term in terms}
    twist = {(0, 0), *memories.values()}
    order = list(range(16))
    swapped = [1, 0, *range(2, 16)]
    slots = jet_slots(terms, order)
    swapped_slots = jet_slots(terms, swapped)

    out.write("\nFINITE-VOLUME HIGHER-JET CERTIFICATES\n")
    out.write("L=4, g=U/t=4, periodic in x and y. Site j=4*x+y, spin up=0, down=1.\n")
    out.write("Majorana index=4*j+2*spin+p for component p+1. M{}=identity.\n")
    out.write("Memory word X{J}Z{K}, qubit index 3*spin+q for local qubit q+1.\n")
    out.write("Each corner contributes (I+zeta*B_j)(I+zeta*A_j), in left-to-right site order.\n")
    out.write("All coefficients use exact Gaussian integers with explicit powers-of-two denominators.\n")
    out.write("\nLocal operators, one row per site and channel\n")
    out.write("site\tx\ty\tchannel\tblock\tMajorana_indices\tmemory_word\tcoefficient\n")
    for term in terms:
        x, y = divmod(term.origin, 4)
        out.write(f"{term.origin}\t{x}\t{y}\t{term.channel}\t{term.block}\t"
                  f"{jet_word_text(term.physical)}\t{jet_memory_text(term.memory)}\t"
                  f"{term.numerator.format(2)}\n")
    out.write("\nMemory twist, one row per unit-coefficient word\n")
    for word in sorted(twist):
        out.write(f"{jet_memory_text(word)}\t1\n")
    if jet_memory_trace((0, 0), twist) != 1:
        raise ValueError("Identity contraction differs from one")
    out.write("\nMemory first moments\nchannel\tphi(P)\n")
    for name, memory in memories.items():
        moment = jet_memory_trace(memory, twist)
        out.write(f"{name}\t{moment}\n")
        if moment != 1:
            raise ValueError(f"Incorrect memory first moment for {name}")
    out.write("\nMemory second moments\nchannel_a\tchannel_b\tphi(Pa Pb)\n")
    for alpha, memory_a in memories.items():
        for beta, memory_b in memories.items():
            word, sign = jet_memory_product(memory_a, memory_b)
            value = sign * jet_memory_trace(word, twist)
            out.write(f"{alpha}\t{beta}\t{value}\n")
            if value != int(alpha == beta):
                raise ValueError(f"Incorrect memory second moment for {alpha},{beta}")
    hbar = defaultdict(lambda: JET_ZERO)
    for term in terms:
        hbar[term.physical] += term.numerator * jet_memory_trace(term.memory, twist)
    hbar = jet_nonzero(hbar)
    second = jet_second_coefficient(slots, twist)
    if second != jet_second_coefficient(swapped_slots, twist):
        raise ValueError("Second Taylor coefficient depends on the tested corner swap")
    channel_squares = defaultdict(lambda: JET_ZERO)
    for channel in memories:
        group = [term for term in terms if term.channel == channel]
        for a in group:
            for b in group:
                sign = jet_clifford_sign(a.physical, b.physical)
                channel_squares[a.physical ^ b.physical] += a.numerator * b.numerator * sign
    scalar_subtraction = 16 * (2 + Fraction(4**2, 16))
    channel_squares[0] -= JetInteger(int(4 * scalar_subtraction), 0)
    if jet_nonzero(channel_squares) != {word: value * 2 for word, value in second.items()}:
        raise ValueError("Direct second coefficient and the channel-square formula disagree")
    out.write("\nSecond Taylor coefficient agrees word by word for the two orders "
              "and with the channel-square formula.\n")
    jet_log_polynomial(out, "Hbar = H4/t", hbar, 2)
    jet_log_polynomial(out, "Theta2", second, 4)
    hbar_squared = defaultdict(lambda: JET_ZERO)
    for a, value_a in hbar.items():
        for b, value_b in hbar.items():
            sign = jet_clifford_sign(a, b)
            hbar_squared[a ^ b] += value_a * value_b * sign
    hbar_squared = jet_nonzero(hbar_squared)
    q3 = jet_nonzero({word: second.get(word, JET_ZERO) * 2 - hbar_squared.get(word, JET_ZERO)
                      for word in second.keys() | hbar_squared.keys()})
    jet_log_polynomial(out, "Q3 = 2*Theta2 - Hbar^2", q3, 4)
    witness = jet_word((0, 4, 5, 16))
    comm_theta = jet_target_commutator(out, "[W][Hbar,Theta2]", hbar, second, witness)
    comm_q3 = jet_target_commutator(out, "[W][Hbar,Q3]", hbar, q3, witness)
    if comm_theta != JetInteger(0, 2) or comm_q3 != JetInteger(0, 4):
        raise ValueError("Nonconservation witness disagrees with the stated coefficients")
    out.write(f"Required [W][Hbar,R2] = {(comm_theta * -1).format(8)}\n")
    ordering_witness = jet_word((1, 12))
    out.write("\nOriginal sites: " + ",".join(map(str, order)) + "\n")
    out.write("Swapped sites: " + ",".join(map(str, swapped)) + "\n")
    original_value = jet_target_third(out, "original", slots, ordering_witness, twist)
    swapped_value = jet_target_third(out, "swapped", swapped_slots, ordering_witness, twist)
    if original_value != JetInteger(0, 1) or swapped_value != JetInteger(0, -1):
        raise ValueError("Corner-swap witness disagrees with the stated coefficients")
    out.write(f"Difference, original minus swapped = {(original_value - swapped_value).format(8)}\n")
    out.write("FINITE-VOLUME HIGHER-JET CERTIFICATES PASSED\n")


def compare_companion_table(table_path, computed):
    with table_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = ["index", "A_up", "B_up", "C_up", "A_down", "B_down", "C_down", "epsilon"]
        bilayer_require(next(reader, None), header, "CSV header")
        expected_rows = [[str(j), *words, str(c)] for j, (words, c) in enumerate(computed, 1)]
        bilayer_require(list(reader) == expected_rows, True, "CSV comparison of all 358 rows")


def main():
    directory = Path(__file__).resolve().parent
    destination = directory / "verification_records.txt"
    companion_table = directory / "bilayer_coefficients.csv"
    out = NamedTemporaryFile(mode="w", newline="\n", encoding="utf-8", prefix=".certificate-",
                            suffix=".tmp", dir=directory, delete=False)
    temp_path = Path(out.name)
    try:
        with out:
            out.write("TETRAHEDRAL BRANCH STRUCTURES AND HUBBARD HAMILTONIAN MATCHING IN TWO DIMENSIONS\n")
            out.write("Supplementary mathematical verification records\n\n")
            table = verify_bilayer(out)
            if companion_table.exists():
                compare_companion_table(companion_table, table)
            verify_jets(out)
            out.write("\nAll certificate checks passed.\n")
        temp_path.replace(destination)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"All certificate checks passed. Wrote {destination}")


if __name__ == "__main__":
    main()
