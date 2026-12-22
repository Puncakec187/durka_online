"""Mixed-policy self-play, with at most one draw and one end sample per deal."""
import numba as nb
import numpy as np


@nb.njit(cache=True)
def take(h,i,n):
    c=h[i];h[i]=h[n-1]
    return c
@nb.njit(cache=True)
def choose(h,n,mode,seen,first,stock):
    best=9999;pick=-1
    for j in range(n):
        c=h[j];r=c//4;s=c%4
        if not first and not (seen>>r)&1:continue
        if stock and not first and s==3 and mode!=0:continue
        score=r*2+40*(s==3)
        if mode and first:
            for k in range(n):
                y=h[k]
                if c!=y and y//4==r and (y%4!=3 or not stock):score-=11
                if mode>=3 and y%4==s:score+=1
        if score<best:
            pick=j;best=score
    return pick
@nb.njit(cache=True)
def defend(h,n,c,mode,seen,first,stock):
    pick=-1;best=999
    for j in range(n):
        q=h[j];r=q//4
        if not (q%4==c%4 and q>c or q%4==3 and c%4!=3):continue
        if (stock and mode>=2 and first and q%4==3 and c%4!=3 and n<=8
             and c//4>= (5 if mode!=4 else 0)):continue
        cost=r*2+50*(q%4==3)
        if mode>=3:
            cost-=4*((seen>>r)&1)
            for k in range(n):
                if h[k]//4==r:cost-=4
        if cost<best:pick=j;best=cost
    return pick


@nb.njit(cache=True)
def as_bits(hand, count):
    mask = 0
    for j in range(count):
        mask |= 1 << hand[j]
    return mask


@nb.njit(cache=True, parallel=True)
def generate(size, offset):
    # Each row has its own RNG seed, so CPU scheduling never changes the split.
    rows = np.zeros((size, 10), dtype=np.int64)
    for i in nb.prange(size):
        np.random.seed(offset + i)
        deck = np.random.permutation(36)
        # Permute the *whole suit*, rather than moving just the bottom card.
        suit = deck[0] % 4
        for j in range(36):
            if deck[j] % 4 == suit:
                deck[j] += 3 - suit
            elif deck[j] % 4 == 3:
                deck[j] += suit - 3
        a, b = np.zeros(36, np.int64), np.zeros(36, np.int64)
        a[:6], b[:6] = deck[30:], deck[24:30]
        na = nbhand = 6
        ta = tb = 41
        for c in a[:6]:
            if c % 4 == 3:
                ta = min(ta, c)
        for c in b[:6]:
            if c % 4 == 3:
                tb = min(tb, c)
        if tb < ta or (tb == ta and np.random.randint(2)):
            a, b = b, a
        ma, mb = np.random.randint(5), np.random.randint(5)
        stock, first, seat = 24, True, 1
        table = np.zeros(12, np.int64)
        pick_end = np.random.randint(4)
        sampled = 0
        row = rows[i]
        for turn in range(120):
            if stock == 0:
                if not row[4]:
                    row[4], row[5], row[6] = as_bits(a, na), as_bits(b, nbhand), seat
                if not pick_end or min(na, nbhand) < 4:
                    row[7], row[8] = as_bits(a, na), as_bits(b, nbhand)
                    break
                pick_end -= 1
            elif turn:
                # A reservoir sample per game prevents long games dominating.
                sampled += 1
                if np.random.randint(sampled) == 0:
                    row[0], row[1] = as_bits(a, na), as_bits(b, nbhand)
                    row[2], row[3] = stock, seat
            used, ranks, took = 0, 0, False
            for k in range(min(nbhand, 5 if first else 6)):
                if not na:
                    break
                idx = choose(a, na, ma, ranks, k == 0, stock > 0)
                if idx < 0:
                    break
                c = take(a, idx, na)
                na -= 1
                table[used] = c
                used += 1
                ranks |= 1 << (c // 4)
                if not na and not stock:
                    break
                if took:
                    continue
                reply = defend(b, nbhand, c, mb, ranks, k == 0, stock > 0)
                if reply < 0:
                    took = True
                    continue
                c = take(b, reply, nbhand)
                nbhand -= 1
                table[used] = c
                used += 1
                ranks |= 1 << (c // 4)
                if not nbhand and not stock:
                    break
            if took:
                b[nbhand:nbhand + used] = table[:used]
                nbhand += used
            while stock and na < 6:
                stock -= 1
                a[na] = deck[stock]
                na += 1
            while stock and nbhand < 6:
                stock -= 1
                b[nbhand] = deck[stock]
                nbhand += 1
            if not na or not nbhand:
                row[9] = seat if not na else -seat
                break
            if not took:
                a, b = b, a
                na, nbhand = nbhand, na
                ma, mb = mb, ma
                seat = -seat
                first = False
        if row[4] and not row[7]:
            row[7], row[8] = row[4], row[5]
    return rows
