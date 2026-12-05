"""
check-human-annotations: run the checks of every integration (one identity per fragment, every fly in every frame;
see flyhostel/data/human_validation/cvat/integration_checks.py) on the validated tables an experiment already has:
the feathers of its last integration (<folder>/IDENTITY_VAL.feather, ROI_0_VAL.feather) and / or the _VAL tables
of its dbfile.

Read-only: the dbfile is opened read-only and nothing is written, unless --output names a folder for the summary.
Exit code 1 when a fragment carries more than one local identity in any of the tables checked.

    check-human-annotations --experiment FlyHostel1_12X_2026-11-11_17-00-00
    check-human-annotations --experiment FlyHostel1_3X_2025-11-19_17-00-00 --tables db --fn-interval 705000 800000
"""
import argparse
import os.path
import sys

from flyhostel.utils import get_basedir, get_dbfile
from flyhostel.utils.utils import get_number_of_animals
from flyhostel.data.human_validation.cvat import integration_checks


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", type=str, required=True)
    ap.add_argument("--folder", type=str, default=None,
                    help="Folder of the integrated feathers. Default: <basedir>/flyhostel/validation")
    ap.add_argument("--tables", choices=["both", "feathers", "db"], default="both",
                    help="Check the feathers of the last integration, the _VAL tables of the dbfile, or both (default: those that exist)")
    ap.add_argument("--fn-interval", type=int, nargs=2, default=None,
                    help="Only check frames first..last (both included). Default: the range of each table")
    ap.add_argument("--output", type=str, default=None,
                    help="Folder where the summary files are saved (one subfolder per table checked). Default: nothing is written")
    return ap


def main(argv=None):
    args = get_parser().parse_args(argv)
    basedir = get_basedir(args.experiment)
    dbfile = get_dbfile(basedir)
    folder = args.folder or os.path.join(basedir, "flyhostel", "validation")
    number_of_animals = get_number_of_animals(args.experiment)
    chunksize = integration_checks.read_chunksize(dbfile)
    first, last = args.fn_interval if args.fn_interval else (None, None)

    sources = []
    if args.tables in ("both", "feathers"):
        if os.path.exists(os.path.join(folder, "IDENTITY_VAL.feather")):
            sources.append(("feathers", folder, lambda: integration_checks.read_feather_tables(folder)))
        elif args.tables == "feathers":
            sys.exit(f"No IDENTITY_VAL.feather in {folder}")
    if args.tables in ("both", "db"):
        sources.append(("db", dbfile, lambda: integration_checks.read_db_tables(dbfile, first, last)))

    failed = False
    checked = 0
    for name, where, read in sources:
        tables = read()
        if tables is None:
            if args.tables == "db":
                sys.exit(f"No IDENTITY_VAL / ROI_0_VAL tables in {dbfile}")
            print(f"No IDENTITY_VAL / ROI_0_VAL tables in {dbfile}")
            continue
        identity, roi0 = tables
        if first is not None:
            identity = identity.loc[(identity["frame_number"] >= first) & (identity["frame_number"] <= last)]
            roi0 = roi0.loc[(roi0["frame_number"] >= first) & (roi0["frame_number"] <= last)]
        result = integration_checks.run_checks(
            identity, roi0, number_of_animals, chunksize, dbfile=dbfile,
            first_frame=first, last_frame=last, label=f"{name}: {where}",
        )
        output = None
        if args.output:
            output = os.path.join(args.output, name)
            os.makedirs(output, exist_ok=True)
        integration_checks.report(result, output)
        checked += 1
        failed = failed or not result["ok"]

    if checked == 0:
        sys.exit("Nothing to check")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
