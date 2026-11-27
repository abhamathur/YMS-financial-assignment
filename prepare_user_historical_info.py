#!/usr/bin/env python3
"""Build user_historical_info.csv: calendar features known before the open of every date.

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

No external/market data is used (the sandbox has no market-data access), only facts about the calendar
that are public long before 09:15 on the date itself:

  weekday          0=Mon .. 4=Fri
  days_since_prev  calendar days since the previous date in data/all_dates.txt (weekend/holiday gaps)
  dom_frac         day of month / days in month
  days_to_expiry   calendar days until the last Tuesday of the month (NSE monthly F&O expiry day;
                   if the date is past this month's, the next month's) - an assumption about the
                   expiry rule, used only as a weak feature
  is_expiry_week   1 if the date is within the 5 calendar days up to and including that expiry
  month_end        1 if the date is within the last 3 calendar days of the month
Everything is a deterministic function of the date list; nothing depends on prices or labels.
"""
import argparse
import calendar
import csv
import datetime


def last_tuesday(y, m):
    d = datetime.date(y, m, calendar.monthrange(y, m)[1])
    while d.weekday() != 1:
        d -= datetime.timedelta(days=1)
    return d


def next_expiry(d):
    e = last_tuesday(d.year, d.month)
    if d > e:
        y, m = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
        e = last_tuesday(y, m)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    a = ap.parse_args()
    dates = sorted(open(a.dates).read().split())
    names = open(a.names).read().split()
    cols = ['date', 'name', 'weekday', 'days_since_prev', 'dom_frac', 'days_to_expiry', 'is_expiry_week', 'month_end']
    prev = None
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in dates:
            d = datetime.datetime.strptime(s, '%Y%m%d').date()
            gap = (d - prev).days if prev else 3
            prev = d
            dim = calendar.monthrange(d.year, d.month)[1]
            exp_gap = (next_expiry(d) - d).days
            row = [d.weekday(), gap, round(d.day / dim, 4), exp_gap, int(exp_gap <= 4), int(dim - d.day <= 2)]
            for n in names:
                w.writerow([s, n] + row)
    print('wrote %s: %d dates x %d names' % (a.out, len(dates), len(names)))


if __name__ == '__main__':
    main()
