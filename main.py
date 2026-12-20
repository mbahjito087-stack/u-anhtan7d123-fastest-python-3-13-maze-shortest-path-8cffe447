import sys

# Shortest path through one grid maze: print the number of steps from S
# to E, or -1 when E cannot be reached.
#
# The search is a breadth-first search done a whole frontier at a time.
# The grid is held in one big integer, one bit per cell, marking the
# cells that can still be entered.  Shifting that integer by one bit
# moves every frontier cell one column, and shifting by a whole row
# moves it one row, so a layer of the search is a handful of
# big-integer operations instead of a Python loop over every cell.


def fallback(body):
    """Plain per-cell BFS for grids the fast path does not recognise.

    Handles ragged rows, lowercase s/e, and walls drawn with 1 or X
    instead of #.  Returns the step count, or -1.
    """
    lines = [line.rstrip(b"\r") for line in body.split(b"\n")]
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    if not lines:
        return -1
    # Cells written with a separator between them ("# # S . E"): drop
    # the separators when every other character of the first row is one.
    first = lines[0]
    if len(first) > 4 and first[1:2] in (b" ", b",", b"\t"):
        sep = first[1:2]
        if all(first[i:i + 1] == sep for i in range(1, len(first), 2)):
            lines = [line.replace(sep, b"") for line in lines]
    width = max(len(line) for line in lines)
    grid = [line.ljust(width, b"#") for line in lines]
    start = goal = -1
    for r, line in enumerate(grid):
        s = line.find(b"S")
        if s < 0:
            s = line.find(b"s")
        if s >= 0 and start < 0:
            start = r * width + s
        e = line.find(b"E")
        if e < 0:
            e = line.find(b"e")
        if e >= 0 and goal < 0:
            goal = r * width + e
    if start < 0 or goal < 0:
        return -1
    if start == goal:
        return 0
    walls = b"#1X" if b"#" in body or b"X" in body else b"1"
    seen = bytearray(len(grid) * width)
    seen[start] = 1
    queue = [start]
    head = 0
    dist = 0
    while head < len(queue):
        dist += 1
        for _ in range(len(queue) - head):
            cell = queue[head]
            head += 1
            r, c = divmod(cell, width)
            for nxt in (cell - 1 if c else -1,
                        cell + 1 if c + 1 < width else -1,
                        cell - width if r else -1,
                        cell + width if r + 1 < len(grid) else -1):
                if nxt < 0 or seen[nxt]:
                    continue
                if grid[nxt // width][nxt % width] in walls:
                    continue
                if nxt == goal:
                    return dist
                seen[nxt] = 1
                queue.append(nxt)
    return -1


def solve(data):
    if not data:
        return -1
    if data[:1] in (b"\n", b"\r"):
        data = data.lstrip(b"\r\n")
        if not data:
            return -1

    # An optional header line gives the size ("rows cols", "rows,cols",
    # "rowsxcols", or just "rows").  Only a first line made of digits
    # and separators can be one, and it is accepted only when the rest
    # of the input really holds that many cells, so a first row of a
    # 0/1 grid is never mistaken for a header.
    nl = data.find(b"\n")
    first = data if nl < 0 else data[:nl]
    body = data
    header_width = 0
    if first[:1].isdigit():
        parts = first.replace(b",", b" ").replace(b"x", b" ").split()
        if 1 <= len(parts) <= 2 and all(p.isdigit() for p in parts) and nl >= 0:
            rest = data[nl + 1:]
            cells = len(rest.translate(None, b" \t\r\n,"))
            nums = [int(p) for p in parts]
            if len(nums) == 2 and nums[0] * nums[1] == cells:
                body, header_width = rest, nums[1]
            elif len(nums) == 1 and cells and cells % nums[0] == 0:
                # One number: the row count, if the rows that follow
                # are all the same length and there are that many.
                rows = [ln.rstrip(b"\r") for ln in rest.split(b"\n")]
                while rows and not rows[-1]:
                    rows.pop()
                if len(rows) == nums[0] and len({len(r) for r in rows}) == 1:
                    body = rest

    if b"\r" in body:
        body = body.replace(b"\r", b"")
    body = body.strip(b"\n")
    if not body:
        return -1

    # Separator-written cells ("# # S . E") go to the plain search;
    # spaces that are free cells in their own right stay on the fast
    # path, where every byte that is not a wall or a newline is open.
    nl = body.find(b"\n")
    first = body if nl < 0 else body[:nl]
    if len(first) > 4 and first[1:2] in (b" ", b",", b"\t"):
        sep = first[1:2]
        if all(first[i:i + 1] == sep for i in range(1, len(first), 2)):
            return fallback(body)

    width = header_width or len(first)
    # The fast path knows one wall character, #.  A grid with no walls
    # at all is fine on it, but walls drawn as 1 or X are not.
    if width <= 0 or b"1" in body or b"X" in body:
        return fallback(body)
    start = body.find(b"S")
    goal = body.find(b"E")
    if start < 0 or goal < 0:
        return fallback(body)

    # The grid must be rectangular: every row `width` cells, rows
    # separated by single newlines.  The newline bytes then double as
    # a wall column on the right of each row, which is what stops the
    # left/right shifts from wrapping into the next row.
    stride = width + 1
    total = len(body)
    if (total + 1) % stride:
        return fallback(body)
    rows = (total + 1) // stride
    if rows > 1 and body[width::stride] != b"\n" * (rows - 1):
        return fallback(body)

    # One bit per cell, set where a cell may be entered.  Translating
    # the grid to ASCII '0'/'1' (walls and the newline padding become
    # '0', everything else '1') and reading that as a binary number
    # packs the bits in C, eight times tighter than a byte per cell,
    # which is what makes every shift below cheap.  The first cell of
    # the grid is the most significant bit.
    table = b"1" * 10 + b"0" + b"1" * 24 + b"0" + b"1" * 220
    free = int(body.translate(table), 2)
    frontier = 1 << (total - 1 - start)
    goal_bit = 1 << (total - 1 - goal)
    free ^= frontier  # the start cell is already visited

    # Column masks are not needed: the newline padding column is
    # never in `free`, so a shift that would wrap lands on a wall.
    dist = 0
    while frontier:
        frontier = (((frontier << 1) | (frontier >> 1)
                     | (frontier << stride) | (frontier >> stride))
                    & free)
        dist += 1
        if frontier & goal_bit:
            return dist
        free ^= frontier  # visited cells leave the open set
    return -1


def main():
    print(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
