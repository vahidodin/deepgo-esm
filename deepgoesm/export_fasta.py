#!/usr/bin/env python

import logging

import click as ck
import pandas as pd

logging.basicConfig(level=logging.INFO)


@ck.command()
@ck.option('--data-file', '-df', default='data/swissprot.pkl',
           help='Pandas dataframe with protein sequences')
@ck.option('--out-file', '-o', default='data/swissprot.fa',
           help='Output FASTA file')
def main(data_file, out_file):
    df = pd.read_pickle(data_file)
    print(len(df))
    with open(out_file, 'w') as f:
        for row in df.itertuples():
            f.write('>' + row.proteins + '\n')
            f.write(row.sequences + '\n')


if __name__ == '__main__':
    main()
