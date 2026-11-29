LIS-MOI:Les valeurs d'OD sont  les ODs brutes, yeast extract (donc pas un métabolite mais il faut le considérer).
EutA n'a pas l'air d'être dans le modèle, donc je suppose qu'il faut le skip. JL a truandé un peu pour le garder, je crois, mais je préfère que tu le skip.
Les 1, ,2 ,3 ect dans le fichier CONC sont dans l'ordre des KO dans le fichier MEDIA avec les KOs.
Le WT a une forte STD parce que c'est une moyenne inter-expériences donc bcp plus de points que les autres.
TARGET c'est la violaceine (en unités arbitraires pour l'instant). Comme sanity check, tu es censé voir des souches qui ne poussent pas, et d'autres qui poussent mais ne produisent pas.
Avoir des souches qui ne poussent pas quand le métabolisme central du glycérol est KO (34/35 ne poussent pas par exemple)

* VIO_media
colonne WT sans ID (==> column exists, but no corresponding row)

* VIO_CONC: 
time unit: hour
BIOMASS: OD (AU) 
TARGET: OD (AU)
