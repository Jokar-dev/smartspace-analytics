"""Reports API — generate CSV, Excel, and PDF exports."""

from __future__ import annotations

import io
from datetime import datetime, timezone, timedelta
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.connection import get_db
from backend.database import crud
from backend.utils.auth import get_current_user
from backend.database.models import User

router = APIRouter()


async def _build_frame_dataframe(
    db: AsyncSession,
    session_id: Optional[str],
    since: datetime,
) -> pd.DataFrame:
    occ = await crud.get_occupancy_history(db, session_id, since, limit=10000)
    eng = await crud.get_engagement_trend(db, session_id, since, limit=10000)
    pos_dist = await crud.get_posture_distribution(db, session_id, since)

    occ_rows = [
        {
            "timestamp": r.recorded_at.isoformat(),
            "occupancy": r.occupancy,
            "max_capacity": r.max_capacity,
            "utilization_pct": round(r.occupancy / max(r.max_capacity, 1) * 100, 1),
            "hour_of_day": r.hour_of_day,
            "day_of_week": r.day_of_week,
        }
        for r in occ
    ]
    return pd.DataFrame(occ_rows)


@router.get("/export/csv")
async def export_csv(
    session_id: Optional[str] = None,
    hours: int = Query(24, ge=1, le=720),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    df    = await _build_frame_dataframe(db, session_id, since)

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    filename = f"smartspace_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        io.BytesIO(buf.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/export/excel")
async def export_excel(
    session_id: Optional[str] = None,
    hours: int = Query(24, ge=1, le=720),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    df    = await _build_frame_dataframe(db, session_id, since)

    # Summary sheet
    pos_dist = await crud.get_posture_distribution(db, session_id, since)
    summary_df = pd.DataFrame([{
        "Metric": k, "Value": v
    } for k, v in pos_dist.items()])

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Occupancy Data", index=False)
        summary_df.to_excel(writer, sheet_name="Posture Summary", index=False)
    buf.seek(0)

    filename = f"smartspace_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/export/pdf")
async def export_pdf(
    session_id: Optional[str] = None,
    hours: int = Query(24, ge=1, le=720),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Generates a lightweight PDF summary report using reportlab.
    Falls back to CSV if reportlab is unavailable.
    """
    since = datetime.now(timezone.utc) - timedelta(hours=hours)

    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet

        occ     = await crud.get_occupancy_history(db, session_id, since, limit=5000)
        pos_dist = await crud.get_posture_distribution(db, session_id, since)
        peak    = await crud.get_peak_hour(db, session_id)

        occupancies = [r.occupancy for r in occ]
        avg_occ     = round(sum(occupancies) / max(len(occupancies), 1), 2)
        max_occ     = max(occupancies) if occupancies else 0

        buf    = io.BytesIO()
        doc    = SimpleDocTemplate(buf, pagesize=letter)
        styles = getSampleStyleSheet()
        story  = []

        story.append(Paragraph("SmartSpace Analytics Report", styles["Title"]))
        story.append(Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
            f"Period: last {hours}h",
            styles["Normal"],
        ))
        story.append(Spacer(1, 20))

        kpi_data = [
            ["Metric", "Value"],
            ["Average Occupancy", str(avg_occ)],
            ["Peak Occupancy", str(max_occ)],
            ["Peak Hour", f"{peak}:00" if peak is not None else "N/A"],
            ["Total Samples", str(len(occupancies))],
        ]
        for state, count in pos_dist.items():
            kpi_data.append([f"Posture — {state}", str(count)])

        table = Table(kpi_data, colWidths=[250, 150])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#355E3B")),
            ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
            ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#E9E3D5"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A3B18A")),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(table)
        doc.build(story)
        buf.seek(0)

        filename = f"smartspace_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        return StreamingResponse(
            buf,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    except ImportError:
        # Graceful fallback to CSV
        df  = await _build_frame_dataframe(db, session_id, since)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        filename = f"smartspace_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        return StreamingResponse(
            io.BytesIO(buf.getvalue().encode("utf-8")),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
