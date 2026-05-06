# CHNB

The Classical Hollywood Narrative Benchmark

## Summary

This repository contains benchmark questions/answers for multimodal narrative understanding of 61 popular Hollywood movies, with questions pertaining to temporality, plot, character, setting, perspective, representation, symbolism and object identification. This research is described in the following article:

David Bamman, Kent Chang, Allison Cooper, Juishan Hsu, Reina Kushihashi, Madison Mar, Arnav Podichetty, Rachael Samberg, Ipek Nil Sancak and Yuhan Shao (2026), "Evaluating Multimodal Narrative Understanding of Popular Hollywood Films", ArXiV (forthcoming).

Information on identifying popular Hollywood movies (that forms the basis of this collection) can be found on a companion repository: [https://github.com/bamman-group/variety-boxoffice/](https://github.com/bamman-group/variety-boxoffice/).


## Data

`data/movie_metadata.tsv` contains metadata for each movie, including:
* title
* year of release
* IMDB id
* video_file_id
* genre
* director
* AFI id
* copyright registration number
* copyright registration date
* Internet Archive URL for mp4 file

`data/benchmark.jsonl` contains the 628 benchmark questions

`data/non_benchmark.jsonl` contains the 151 non-benchmark (memorized) questions

Each jsonl file contains the following fields:

* question ID (qid)
* video_file_id (keyed to same field in `movie_metadata.tsv`)
* category (Temporality, Plot, Character, etc.)
* question
* option_A
* option_B
* option_C
* option_C
* answer (choice among A B C D)


## Download movies

```
cd scripts
chmod 755 download_movies.sh
./download_movies.sh
```

## Notes

The films that comprise this benchmark were selected based on publication years prior to 1931 or to lack of evidence of required registration renewal; while we exclude several categories of protected films (e.g., adaptations of copyrighted works), inclusion does not constitute a legal warranty of public domain status. 

